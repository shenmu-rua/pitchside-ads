"""批量检测（M4：FR-W5，第 10 节的可靠与安全要求）。"""

import io
import queue
import time
import zipfile

from fastapi.testclient import TestClient

from pitchside_api.app import API_PREFIX, create_app
from pitchside_api.batches import INTERRUPTED, _zip_name
from pitchside_api.db import DB_FILE, Database, api_dir

URL = f"{API_PREFIX}/batches"
RED, BLUE = (200, 30, 30), (30, 60, 200)


def wait(client, batch_id, timeout=10.0):
    """每 0.05 秒查一次，直到任务结束。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"{URL}/{batch_id}").json()
        if body["status"] in ("finished", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"批量任务 {batch_id} 没有在 {timeout} 秒内结束")


def as_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_bad_images_fail_alone_and_the_rest_go_on(stub_model, client, image_bytes):
    """AC-2：坏图、超大的图只记为失败；其余每张一条历史记录，标明所属任务；进度走完。"""
    jpeg = image_bytes(RED)
    files = [
        ("files", ("a.jpg", jpeg, "image/jpeg")),
        ("files", ("b.jpg", jpeg[:200], "image/jpeg")),  # 截断
        ("files", ("c.png", image_bytes(BLUE, fmt="PNG"), "image/png")),
        ("files", ("d.jpg", b"\xff" * (10 * 1024 * 1024 + 1), "image/jpeg")),  # 超过 10 MB
        ("files", ("e.txt", b"not an image", "text/plain")),
    ]
    created = client.post(URL, files=files)
    assert created.status_code == 202
    assert created.json()["total"] == 5 and created.json()["skipped"] == 0
    body = wait(client, created.json()["id"])
    assert (body["status"], body["total"], body["done"], body["failed"]) == ("finished", 5, 5, 3)
    items = {i["filename"]: i for i in body["items"]}
    assert items["a.jpg"]["status"] == "done" and items["a.jpg"]["violation"] is True
    assert items["c.png"]["status"] == "done" and items["c.png"]["violation"] is False
    assert "打不开" in items["b.jpg"]["error"] and "10 MB" in items["d.jpg"]["error"]
    assert "打不开" in items["e.txt"]["error"]
    record = client.get(f"{API_PREFIX}/records/{items['a.jpg']['record_id']}").json()
    assert record["batch_id"] == body["id"] and record["filename"] == "a.jpg"


def test_zip_is_read_member_by_member(stub_model, client, image_bytes):
    """zip：只认 jpg、png；跳过非图片文件和 __MACOSX、隐藏文件；成员名里的 .. 不会变成路径；保留子目录方便辨认。"""
    data = as_zip(
        {
            "site01/cam1_0002.jpg": image_bytes(BLUE),
            "site01/cam1_0001.jpg": image_bytes(RED),
            "../../evil.png": image_bytes(RED, fmt="PNG"),
            "readme.txt": b"hello",
            "__MACOSX/site01/._cam1_0001.jpg": b"junk",
            ".DS_Store": b"junk",
        }
    )
    created = client.post(URL, files=[("files", ("photos.zip", data, "application/zip"))])
    assert created.json()["total"] == 3 and created.json()["skipped"] == 1
    body = wait(client, created.json()["id"])
    assert [i["filename"] for i in body["items"]] == [
        "evil.png",
        "site01/cam1_0001.jpg",
        "site01/cam1_0002.jpg",
    ]
    assert [i["violation"] for i in body["items"]] == [True, True, False]
    assert not (api_dir().parent / "evil.png").exists()


def test_zip_member_lying_about_its_size_is_cut_off(stub_model, client):
    """zip 头里写的大小不可信：实际读出超过 10 MB 的成员记为失败（压缩炸弹）。"""
    data = as_zip({"bomb.jpg": b"\x00" * (10 * 1024 * 1024 + 5)})  # 压缩后只有十几 KB
    created = client.post(URL, files=[("files", ("bomb.zip", data, "application/zip"))])
    body = wait(client, created.json()["id"])
    assert body["failed"] == 1 and "10 MB" in body["items"][0]["error"]


def test_windows_zip_names_in_gbk_are_readable():
    """Windows 自带的压缩按 GBK 存中文名、不标 UTF-8：按 GBK 读回来，不显示乱码。"""
    info = zipfile.ZipInfo("现场照片.jpg".encode("gbk").decode("cp437"))
    info.flag_bits = 0
    assert _zip_name(info) == "现场照片.jpg"


def test_whole_request_problems_are_refused(stub_model, client, image_bytes):
    """zip 和图片混着传、坏 zip、zip 里没有图片、超过 500 张：整个请求拒绝，带说明和提示。"""
    jpeg = ("files", ("a.jpg", image_bytes(RED), "image/jpeg"))
    cases = [
        ([jpeg, ("files", ("b.zip", as_zip({"x.jpg": b"1"}), "application/zip"))], 400, "单独"),
        ([("files", ("b.zip", b"not a zip", "application/zip"))], 400, "zip"),
        ([("files", ("b.zip", as_zip({"a.txt": b"1"}), "application/zip"))], 400, "没有"),
        (
            [
                (
                    "files",
                    ("many.zip", as_zip({f"{i}.png": b"1" for i in range(501)}), "application/zip"),
                )
            ],
            413,
            "500",
        ),
    ]
    for files, status, word in cases:
        response = client.post(URL, files=files)
        assert response.status_code == status, word
        assert word in response.json()["message"] and response.json()["hint"]
    assert client.post(URL).status_code == 422


def test_needs_a_model(client, image_bytes):
    """还没有可用的模型：503，不排队。"""
    response = client.post(URL, files=[("files", ("a.jpg", image_bytes(RED), "image/jpeg"))])
    assert response.status_code == 503


def test_full_queue_refuses_only_the_new_batch(stub_model, client, image_bytes, monkeypatch):
    """排队的任务满了：503；只把新任务标为失败，不影响已经在排队的。"""
    runner = client.app.state.batches
    first = client.post(URL, files=[("files", ("a.jpg", image_bytes(RED), "image/jpeg"))]).json()
    wait(client, first["id"])

    def full(job):
        raise queue.Full

    monkeypatch.setattr(runner.jobs, "put_nowait", full)
    response = client.post(URL, files=[("files", ("b.jpg", image_bytes(RED), "image/jpeg"))])
    assert response.status_code == 503 and "排队" in response.json()["message"]
    assert client.get(f"{URL}/{first['id']}").json()["status"] == "finished"


def test_restart_marks_unfinished_batches_failed(stub_model, workspace):
    """后端重启：进行中的任务标为失败，没做的图写明原因；已完成的记录不丢。"""
    db = Database(workspace / "var" / "api" / DB_FILE)
    db.create_batch(
        "b1", "2026-12-14T10:00:00+08:00", [("a.jpg", None), ("b.jpg", "超过 10 MB 的上限")]
    )
    db.set_batch_status("b1", "running")
    with TestClient(create_app()) as client:
        body = client.get(f"{URL}/b1").json()
        assert client.get(f"{URL}/nope").status_code == 404
    assert (body["status"], body["done"], body["failed"]) == ("failed", 2, 2)
    assert body["items"][0]["error"] == INTERRUPTED
    assert body["items"][1]["error"] == "超过 10 MB 的上限"

"""单图检测与历史写入（M3：FR-W4、FR-W7、FR-W13，第 10 节的安全要求）。"""

import io
import threading

from click.testing import CliRunner
from fastapi.testclient import TestClient
from PIL import Image

from pitchside_ads.cli import cli
from pitchside_ads.common.draw import find_font
from pitchside_api.app import API_PREFIX, create_app
from pitchside_api.records import detect_and_record

URL = f"{API_PREFIX}/detections"
RED, BLUE = (200, 30, 30), (30, 60, 200)


def upload(client, data, name="site.jpg", mime="image/jpeg"):
    return client.post(URL, files={"file": (name, data, mime)})


def test_detection_returns_result_and_writes_history(
    stub_model, dataset_config, client, image_bytes
):
    """一张偏红的图：有 head → 违规；结果带显示名、框、当时的模型与阈值；历史里能查到同样的内容。"""
    data = image_bytes(RED)
    response = upload(client, data)
    assert response.status_code == 201
    body = response.json()
    assert body["violation"] is True
    assert body["model"] == {
        "ref": stub_model.ref,
        "display_name": stub_model.display_name,
        "backend": "api-stub",
    }
    assert body["thresholds"] == {"helmet": 0.2, "head": 0.5} and body["alarm_class"] == "head"
    head = "未戴安全帽" if find_font() else "head"  # 没有中文字体时，核心库画的和这里给的都是类别名
    assert body["detections"] == [
        {"cls": "head", "display_name": head, "score": 0.9, "box": [4.0, 4.0, 20.0, 20.0]}
    ]  # 0.3 的 head 低于 head 的阈值 0.5，由核心库过滤掉
    assert body["display_names"] == {
        "helmet": "已戴安全帽" if find_font() else "helmet",
        "head": head,
    }
    assert (body["width"], body["height"], body["batch_id"]) == (64, 48, None)
    assert client.get(f"{API_PREFIX}/records/{body['id']}").json() == body


def test_files_are_stored_under_var_with_generated_names(
    stub_model, client, workspace, image_bytes
):
    """原图原样存进 var/api/images/<日期>/，文件名是记录编号；画好的图另存一份；都通过接口取。"""
    data = image_bytes(BLUE, fmt="PNG")
    body = upload(client, data, name="../../etc/passwd.png", mime="image/png").json()
    assert body["violation"] is False and body["filename"] == "passwd.png"
    stored = sorted(
        p.relative_to(workspace).as_posix() for p in (workspace / "var/api/images").rglob("*.*")
    )
    day = body["created_at"][:10]
    assert stored == [
        f"var/api/images/{day}/{body['id']}.png",
        f"var/api/images/{day}/{body['id']}.rendered.jpg",
    ]
    original = client.get(body["image_url"])
    assert original.content == data and original.headers["content-type"] == "image/png"
    rendered = client.get(body["rendered_url"])
    assert rendered.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(rendered.content)).size == (64, 48)
    assert "immutable" in rendered.headers["cache-control"]


def test_old_records_keep_their_model_and_verdict(make_model, workspace, image_bytes):
    """FR-W7 / AC-3：切换模型之后，旧记录的模型、阈值、判定都不变。"""
    make_model(
        "20261214-100000-aaaa", predictor="api-stub", thresholds={"helmet": 0.2, "head": 0.5}
    )
    make_model(
        "20261214-110000-bbbb",
        predictor="api-stub",
        thresholds={"helmet": 0.2, "head": 0.95},
        aliases=(),
    )
    with TestClient(create_app()) as client:
        client.put(
            f"{API_PREFIX}/models/current", json={"ref": "helmet/train/20261214-100000-aaaa"}
        )
        before = upload(client, image_bytes(RED)).json()
        assert before["violation"] is True
        client.put(
            f"{API_PREFIX}/models/current", json={"ref": "helmet/train/20261214-110000-bbbb"}
        )
        after = upload(client, image_bytes(RED)).json()
        assert after["violation"] is False  # 新模型 head 阈值 0.95：同样的图不再违规
        assert client.get(f"{API_PREFIX}/records/{before['id']}").json() == before


def test_rejects_what_is_not_a_usable_image(stub, stub_model, client, image_bytes):
    """不是图片、空文件、截断的图、GIF、像素太多：415 或 413，都带说明和提示；没有写历史。"""
    jpeg = image_bytes(RED)
    gif = image_bytes(RED, fmt="GIF")
    huge = io.BytesIO()
    Image.new("1", (7000, 7000)).save(huge, format="PNG")  # 不到 1 MB，解压后 4900 万像素
    cases = {
        "a.txt": (b"hello", 415),
        "b.jpg": (b"", 415),
        "c.jpg": (jpeg[: len(jpeg) // 2], 415),
        "d.gif": (gif, 415),
        "e.png": (huge.getvalue(), 413),
    }
    for name, (data, status) in cases.items():
        response = upload(client, data, name=name)
        assert response.status_code == status, name
        assert response.json()["message"] and response.json()["hint"], name
    assert client.get(f"{API_PREFIX}/health").status_code == 200
    assert stub.calls == 1  # 只有加载模型时的预热，坏图没有进预测器


def test_too_large_upload_is_refused_before_reading(stub_model, client):
    """超过 10 MB：按 Content-Length 直接 413，不进检测。"""
    response = upload(client, b"\xff" * (11 * 1024 * 1024 + 10))
    assert response.status_code == 413 and "MB" in response.json()["message"]


def test_too_large_chunked_body_is_refused(stub_model, client):
    """没有 Content-Length（分块传输）时，边读边数，超过上限一样是 413。"""

    def chunks():
        for _ in range(13):
            yield b"x" * (1024 * 1024)

    response = client.post(
        URL, content=chunks(), headers={"content-type": "multipart/form-data; boundary=b"}
    )
    assert response.status_code == 413


def test_no_model_means_503(client, image_bytes):
    """还没有可用的模型：503，提示先选模型。"""
    response = upload(client, image_bytes(RED))
    assert response.status_code == 503
    assert response.json()["message"] == "还没有可用的模型"


def test_missing_record_and_image(stub_model, client, image_bytes):
    """没有的记录、没有的图片种类：404 或 422，都是 {message, hint}。"""
    assert client.get(f"{API_PREFIX}/records/nope").status_code == 404
    assert client.get(f"{API_PREFIX}/images/nope/original").json()["hint"]
    body = upload(client, image_bytes(RED)).json()
    assert client.get(f"{API_PREFIX}/images/{body['id']}/secret").status_code == 422


def test_predictions_run_one_at_a_time(stub, stub_model, client, image_bytes):
    """几个请求同时检测：预测器里同一时间只有一张图（硬性约束 2）；每张都写了历史。"""
    state = client.app.state.pitchside
    stub.reset()
    ids, errors = [], []

    def work(i):
        try:
            ids.append(detect_and_record(state, image_bytes((i * 30, 40, 90)), f"{i}.jpg").id)
        except Exception as exc:  # 线程里的错误要带出来
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(set(ids)) == 8
    assert stub.peak == 1 and stub.calls == 8
    assert state.detector.loads == 1


def test_reset_does_not_touch_var_api(stub_model, client, workspace, image_bytes):
    """AC-7：清理工作区（需求原文写的 pitchside reset --yes 缺 --all，这里用清理范围最大的 --all）之后，
    var/api/ 下的数据库和图片都还在。"""
    body = upload(client, image_bytes(RED)).json()
    before = sorted(
        p.relative_to(workspace) for p in (workspace / "var" / "api").rglob("*") if p.is_file()
    )
    result = CliRunner().invoke(cli, ["reset", "--all", "--yes"])
    assert result.exit_code == 0, result.output
    after = sorted(
        p.relative_to(workspace) for p in (workspace / "var" / "api").rglob("*") if p.is_file()
    )
    assert "runs/" in result.output  # 确实清理了：模型所在的 runs/ 被移进了回收区
    assert before == after and len(after) >= 3
    assert client.get(f"{API_PREFIX}/records/{body['id']}").json() == body


def test_a_broken_image_is_never_a_server_error(stub_model, client, monkeypatch):
    """装了 ultralytics 的电脑上，它改写过的 Image.open 遇到坏图会抛 ImportError：仍然是 415，不是 500。"""

    def patched(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'pi_heif'")

    monkeypatch.setattr(Image, "open", patched)
    for data in (b"hello", b"\xff\xd8\xff" + b"broken" * 20):  # 不像图片；文件头像 JPEG，里面是坏的
        response = upload(client, data)
        assert response.status_code == 415 and "打不开" in response.json()["message"]

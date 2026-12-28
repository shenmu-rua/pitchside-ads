"""一致性（FR-W14 / AC-6）：同一张图、同一个模型和阈值，Web 端的检测结果与 pitchside infer run 完全一致，画好的图也逐像素相同。

Web 端不写检测逻辑，两边走的是同一个核心库：这条测试守住这一点。
用 demo 预测器：它读图片旁边的标注，再加上漏检、框偏、认错类别、背景误报等确定的“错误”，结果里有各种框，比较才有意义。
所以先定好记录编号，在后端将要存图的位置旁边放好标注（images/ → labels/），再上传。
"""

import io
import itertools
from datetime import date

from click.testing import CliRunner
from PIL import Image, ImageChops

from pitchside_ads.cli import cli
from pitchside_ads.common.fileio import read_jsonl
from pitchside_ads.common.runs import list_runs
from pitchside_api import records
from pitchside_api.app import API_PREFIX


def test_web_and_command_line_agree(workspace, make_model, monkeypatch):
    """6 张带标注的图：Web 端每张的检测结果与 pitchside infer run 逐框相同；画好的图逐像素相同。"""
    from fastapi.testclient import TestClient

    from pitchside_api.app import create_app

    make_model(thresholds={"helmet": 0.3, "head": 0.3})
    ids = iter(f"same{i:012d}" for i in itertools.count())
    monkeypatch.setattr(records, "new_id", lambda: next(ids))
    day = date.today().isoformat()
    labels = workspace / "var" / "api" / "labels" / day
    labels.mkdir(parents=True)
    web, files = [], []
    with TestClient(create_app()) as client:
        for i in range(6):
            (labels / f"same{i:012d}.txt").write_text(
                "0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n1 0.5 0.3 0.2 0.3\n", encoding="utf-8"
            )
            buffer = io.BytesIO()
            Image.new("RGB", (64, 48), (i * 40, 90, 160)).save(buffer, format="JPEG")
            body = client.post(
                f"{API_PREFIX}/detections",
                files={"file": (f"cam_{i}.jpg", buffer.getvalue(), "image/jpeg")},
            ).json()
            web.append(body)
            files.append(workspace / "var" / "api" / "images" / day / f"{body['id']}.jpg")
        rendered = [Image.open(io.BytesIO(client.get(b["rendered_url"]).content)) for b in web]

    found = [
        [{k: d[k] for k in ("cls", "score", "box")} for d in body["detections"]] for body in web
    ]
    assert sum(len(f) for f in found) >= 10, "demo 预测器应当给出足够多的框，比较才有意义"
    assert len({d["cls"] for f in found for d in f}) == 2

    config = workspace / "configs" / "infer"
    config.mkdir(parents=True, exist_ok=True)
    for i, (path, expected) in enumerate(zip(files, found, strict=True)):
        rel = path.relative_to(workspace).as_posix()
        (config / f"same-{i}.yaml").write_text(
            f"source: {{type: image, params: {{path: {rel}}}}}\nmodel: helmet-prod\nbackend: demo\n"
            "outputs: [json, images]\n",
            encoding="utf-8",
        )
        before = {r["dir"] for r in list_runs(stage="infer")}
        result = CliRunner().invoke(cli, ["infer", "run", f"same-{i}"])
        assert result.exit_code == 0, result.output
        # 同一秒里的两次运行按编号里的随机码排序，“最新的一次”靠不住：取这次新出现的那个
        (new,) = {r["dir"] for r in list_runs(stage="infer")} - before
        run = workspace / new
        command_line = read_jsonl(run / "detections.jsonl")
        assert [r["detections"] for r in command_line] == [expected], path.name
        drawn = Image.open(next((run / "frames").glob("*.jpg")))
        assert (
            ImageChops.difference(drawn.convert("RGB"), rendered[i].convert("RGB")).getbbox()
            is None
        )

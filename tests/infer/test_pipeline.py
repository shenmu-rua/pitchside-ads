"""多线程流水线：离线一帧不丢；四段都计时（线程里也能找到当前运行）；实时模式丢旧帧、队列不超限；
任一阶段出错，整条流水线很快停下并说清是哪个阶段。"""

import threading
import time

import pytest

from pitchside_ads.common.fileio import read_json, read_jsonl
from pitchside_ads.common.run import start_run
from pitchside_ads.infer.config import parse_infer_config
from pitchside_ads.infer.draw import Renderer
from pitchside_ads.infer.pipeline import PipelineError, run_pipeline
from pitchside_ads.infer.service import STAGES, plan_inference
from pitchside_ads.models.predictors.demo import DemoPredictor


def plan(mode="offline", queue_size=2, outputs=("json", "images")):
    data = {"source": {"type": "folder", "params": {"path": "pics/images"}}, "model": "helmet-demo-n-20261214-1000",
            "outputs": list(outputs), "pipeline": {"threads": True, "mode": mode, "queue_size": queue_size}}  # fmt: skip
    return plan_inference(parse_infer_config(data, name="pics", where="configs/infer/pics.yaml"))


def test_offline_pipeline_keeps_every_frame(demo_model, labeled_images):
    """离线：4 帧进、4 帧出，顺序不变；四段都在各自的线程里计时，汇总进 run.json。"""
    with start_run("infer", dataset="helmet") as run:
        result = run_pipeline(plan(), run=run)
    assert (result["frames"], result["dropped"], result["stopped"]) == (4, 0, False)
    assert [r["frame"] for r in read_jsonl(run.dir / "detections.jsonl")] == [0, 1, 2, 3]
    perf = read_json(run.dir / "run.json")["summary"]["perf"]
    assert all(perf[s]["count"] >= 4 for s in STAGES)


def test_realtime_pipeline_drops_old_frames_when_inference_is_slow(
    demo_model, labeled_images, monkeypatch
):
    """实时：推理很慢（每帧 50 毫秒）、取帧很快：丢掉旧帧，队列从不超过上限。"""
    real = DemoPredictor.predict

    def slow(self, images):
        time.sleep(0.05)
        return real(self, images)

    monkeypatch.setattr(DemoPredictor, "predict", slow)
    for i in range(4, 40):  # 再多放一些图，让取帧远远跑在推理前面
        (labeled_images / f"cam_{i}.jpg").write_bytes((labeled_images / "cam_0.jpg").read_bytes())
    with start_run("infer", dataset="helmet") as run:
        result = run_pipeline(plan(mode="realtime", queue_size=2, outputs=("json",)), run=run)
    assert result["dropped"] > 0 and result["frames"] + result["dropped"] == 40
    assert max(result["peak"]) <= 2


def test_an_error_in_one_stage_stops_the_whole_pipeline(demo_model, labeled_images, monkeypatch):
    """绘制阶段出错：整条流水线很快停下，报告是哪个阶段、什么错误；输出照样收尾。"""

    def broken(self, image, detections):
        raise ValueError("字体文件坏了")

    monkeypatch.setattr(Renderer, "draw", broken)
    started = time.perf_counter()
    with pytest.raises(PipelineError) as info, start_run("infer", dataset="helmet") as run:
        run_pipeline(plan(), run=run)
    assert "“绘制”阶段出错" in info.value.message and "字体文件坏了" in info.value.message
    assert time.perf_counter() - started < 3
    assert read_json(run.dir / "run.json")["status"] == "failed"


def test_an_outside_stop_ends_the_pipeline_quickly(demo_model, labeled_images, monkeypatch):
    """外部的停止信号（桌面端的“停止”按钮，D9）：不再取新的帧，已经取到的都写出去，结果标明被叫停。

    推理到第 3 帧时叫停，不用固定的秒数：慢的电脑上，0.2 秒可能一帧都还没开始。
    """
    real, stop, asked = DemoPredictor.predict, threading.Event(), []

    def third_frame_stops(self, images):
        asked.append(time.perf_counter())
        if len(asked) == 3:
            stop.set()
        return real(self, images)

    for i in range(4, 60):
        (labeled_images / f"cam_{i}.jpg").write_bytes((labeled_images / "cam_0.jpg").read_bytes())
    ready = plan(outputs=("json",))  # 准备时会预热一次推理，不算在内
    monkeypatch.setattr(DemoPredictor, "predict", third_frame_stops)
    with start_run("infer", dataset="helmet") as run:
        result = run_pipeline(ready, run=run, stop=stop)
    assert time.perf_counter() - asked[2] < 1.5
    assert result["stopped"] is True and result["frames"] == len(asked) and 3 <= len(asked) < 60
    assert len(list(read_jsonl(run.dir / "detections.jsonl"))) == result["frames"]

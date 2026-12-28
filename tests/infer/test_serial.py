"""串行推理：取帧、推理、绘制、输出四段各自计时；按每个类别的阈值过滤；使用者叫停时干净地结束。"""

from pitchside_ads.common.fileio import read_json, read_jsonl
from pitchside_ads.common.run import start_run
from pitchside_ads.infer.config import parse_infer_config
from pitchside_ads.infer.output import OUTPUTS, StopRequested
from pitchside_ads.infer.service import STAGES, plan_inference, run_serial


def config(**changes):
    data = {"source": {"type": "folder", "params": {"path": "pics/images"}}, "model": "helmet-demo-n-20261214-1000",
            "outputs": [{"type": "json"}, {"type": "images"}], **changes}  # fmt: skip
    return parse_infer_config(data, name="pics", where="configs/infer/pics.yaml")


def test_serial_loop_times_every_stage(demo_model, labeled_images):
    """4 张图：每一段计时 4 次（取帧多 1 次：最后一次发现已经没有帧了），汇总进 run.json；JSON 每帧一行；画好的图存了 4 张。"""
    plan = plan_inference(config())
    with start_run("infer", dataset="helmet") as run:
        result = run_serial(plan, run=run)
    assert result["frames"] == 4 and result["stopped"] is False and result["fps"] > 0
    perf = read_json(run.dir / "run.json")["summary"]["perf"]
    assert {name: perf[name]["count"] for name in STAGES} == {
        "取帧": 5,
        "推理": 4,
        "绘制": 4,
        "输出": 4,
    }
    assert (
        len(read_jsonl(run.dir / "detections.jsonl")) == 4
        and len(list((run.dir / "frames").iterdir())) == 4
    )


def test_thresholds_are_applied_per_class(demo_model, labeled_images):
    """阈值都是 0.5：demo 的低置信度杂框（低于 0.2）一个都不留；模型说明里的阈值写多少用多少。"""
    plan = plan_inference(config(outputs=[{"type": "json"}]))
    assert plan.thresholds == {"helmet": 0.5, "head": 0.5} and plan.needs_render is False
    with start_run("infer", dataset="helmet") as run:
        run_serial(plan, run=run)
    scores = [
        d["score"] for row in read_jsonl(run.dir / "detections.jsonl") for d in row["detections"]
    ]
    assert scores and min(scores) >= 0.5


def test_predictor_is_warmed_up_before_timing(demo_model, labeled_images, monkeypatch):
    """准备推理时先预热一次：预测器被调用 5 次，计时的“推理”只有 4 次。"""
    from pitchside_ads.models.predictors.demo import DemoPredictor

    calls = []
    real = DemoPredictor.predict

    def counting(self, images):
        calls.append(len(images))
        return real(self, images)

    monkeypatch.setattr(DemoPredictor, "predict", counting)
    plan = plan_inference(config(outputs=[{"type": "json"}]))
    assert len(calls) == 1
    with start_run("infer", dataset="helmet") as run:
        run_serial(plan, run=run)
    assert (
        len(calls) == 5 and read_json(run.dir / "run.json")["summary"]["perf"]["推理"]["count"] == 4
    )


def test_stop_request_ends_cleanly(demo_model, labeled_images, monkeypatch):
    """输出要求停下（比如窗口里按了 Esc）：不再取帧，输出照样收尾。"""
    json_output = OUTPUTS.get("json")
    calls = {"closed": 0}
    real_write, real_close = json_output.write, json_output.close

    def write(self, frame, detections, rendered):
        real_write(self, frame, detections, rendered)
        if frame.index == 1:
            raise StopRequested("够了")

    def close(self):
        calls["closed"] += 1
        real_close(self)

    monkeypatch.setattr(json_output, "write", write)
    monkeypatch.setattr(json_output, "close", close)
    plan = plan_inference(config(outputs=[{"type": "json"}]))
    with start_run("infer", dataset="helmet") as run:
        result = run_serial(plan, run=run)
    assert (result["frames"], result["stopped"], calls["closed"]) == (1, True, 1)

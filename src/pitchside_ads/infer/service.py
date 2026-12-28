"""推理流程（ADR 0029）：先写最朴素的串行循环，再量。

    取帧 → 推理 → 绘制 → 输出，一帧做完再做下一帧

每一段都用 D0 的计时工具计时：记进这次运行的 perf.jsonl，运行结束时汇总进 run.json 的 summary.perf。
凭感觉优化，很可能优化错地方；分段耗时表告诉你瓶颈在哪，再动手。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.perf import timer
from pitchside_ads.common.run import Run
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.infer.config import InferConfig, resolve_thresholds
from pitchside_ads.infer.draw import Renderer
from pitchside_ads.infer.frames import Frame, open_source
from pitchside_ads.infer.output import OUTPUTS, Output, StopRequested, open_output
from pitchside_ads.models.catalog import ModelEntry, find_model
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import Predictor, load_predictor

logger = logging.getLogger(__name__)
STAGES = ("取帧", "推理", "绘制", "输出")


@dataclass
class InferPlan:
    """准备好的推理：模型、阈值、预测器、绘制、怎样打开帧源。输出要在运行目录里打开，见 open_outputs。"""

    config: InferConfig
    model: ModelEntry
    thresholds: dict[str, float]
    predictor: Predictor
    renderer: Renderer
    frames: Callable[[], Iterator[Frame]]

    @property
    def needs_render(self) -> bool:
        """有没有输出需要画好的图：一个都没有时，连画都不用画。"""
        return any(OUTPUTS.entry(o.type).meta.get("rendered", False) for o in self.config.outputs)


def plan_inference(config: InferConfig) -> InferPlan:
    """准备推理：找到模型，读出阈值，准备预测器与绘制。还没有开始读帧。

    Raises:
        ModelNotFoundError、ConfigError、PredictorUnavailableError: 模型、阈值、后端有问题。
    """
    entry = find_model(config.model)
    thresholds = resolve_thresholds(entry.card, config.thresholds)
    # 预测器只要输出不低于最低阈值的框，具体到每个类别再按各自的阈值过滤
    predictor = load_predictor(entry, config.backend or None, conf=min(thresholds.values()))
    try:
        names = load_dataset_config(entry.card.dataset.partition("@")[0]).display_names
    except PitchsideError:
        names = {}  # 数据集配置不在（比如模型拷到了另一台电脑）：用类别名
    renderer = Renderer(entry.card.classes, names)
    # 预热：正式开始之前先用一张空白图预测一次。加载模型、初始化的开销（Ultralytics 第一次预测要好几秒）
    # 不算进分段耗时，也不会让实时模式在第一帧上丢掉一大批画面；D0 的 benchmark 先预热也是这个道理
    predictor.predict([Image.new("RGB", (entry.card.imgsz, entry.card.imgsz))])
    return InferPlan(
        config,
        entry,
        thresholds,
        predictor,
        renderer,
        lambda: open_source(config.source.type, config.source.params),
    )


def open_outputs(plan: InferPlan, folder: Any) -> list[Output]:
    """在运行目录里打开配置的全部输出。"""
    return [open_output(o.type, o.params, folder) for o in plan.config.outputs]


def keep(detections: list[Detection], thresholds: dict[str, float]) -> list[Detection]:
    """按每个类别自己的阈值过滤。"""
    return [d for d in detections if d.score >= thresholds.get(d.cls, 1.0)]


def predict_frame(plan: InferPlan, frame: Frame) -> list[Detection]:
    """预测一帧：来自文件的帧交路径（有的预测器要读文件旁边的东西），否则交内存里的图像。"""
    source: Any = frame.path if frame.path is not None else frame.image
    return keep(plan.predictor.predict([source])[0], plan.thresholds)


def render_frame(plan: InferPlan, frame: Frame, detections: list[Detection]) -> Image.Image | None:
    """画好这一帧；没有输出需要画好的图时返回 None。"""
    return plan.renderer.draw(frame.image, detections) if plan.needs_render else None


def run_serial(plan: InferPlan, *, run: Run) -> dict[str, Any]:
    """最朴素的串行循环：取一帧、推理、绘制、输出，再取下一帧。每一段都计时。

    Returns:
        {"frames": 帧数, "seconds": 总用时, "fps": 每秒帧数, "stopped": 是否被使用者叫停}
    """
    outputs = open_outputs(plan, run.dir)
    frames, count, stopped = plan.frames(), 0, False
    start = time.perf_counter()
    try:
        while True:
            with timer("取帧"):
                frame = next(frames, None)
            if frame is None:
                break
            with timer("推理"):
                detections = predict_frame(plan, frame)
            with timer("绘制"):
                rendered = render_frame(plan, frame, detections)
            with timer("输出"):
                for output in outputs:
                    output.write(frame, detections, rendered)
            count += 1
    except StopRequested as exc:
        logger.info("推理被叫停：%s", exc)
        stopped = True
    finally:
        for output in outputs:
            output.close()
    seconds = time.perf_counter() - start
    return {
        "frames": count,
        "seconds": round(seconds, 3),
        "fps": round(count / seconds, 2) if seconds else 0.0,
        "stopped": stopped,
    }

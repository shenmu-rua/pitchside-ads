"""pitchside eval errors 的工作：读一次评估的预测，做错误分析，画出错误最多的样例图（ADR 0026）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pitchside_ads.common.draw import DrawBox, draw_boxes, find_font
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.runs import find_run
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.data.core.version import find_version
from pitchside_ads.eval.analysis import (
    KIND_TEXT,
    KINDS,
    ErrorItem,
    analyze,
    summarize,
    worst_samples,
)
from pitchside_ads.eval.service import METRICS, PREDICTIONS
from pitchside_ads.models.prediction import Detection

ERRORS_DIR = "errors"


class NotAnEvaluationError(PitchsideError):
    """给的运行不是一次完成了的评估。"""


def load_evaluation(
    ref: str,
) -> tuple[dict[str, Any], Path, list, dict[str, list[Detection]], Path]:
    """读出一次评估：(metrics, 评估运行目录, 样本, 预测, 图片目录)。

    Raises:
        RunNotFoundError: 找不到这次运行。
        NotAnEvaluationError: 它不是评估，或者没有完成。
    """
    record = find_run(ref)
    folder = get_workspace() / record["dir"]
    if record.get("stage") != "eval" or not (folder / METRICS).is_file():
        raise NotAnEvaluationError(
            f"{record['ref']} 不是一次完成了的评估",
            hint="用 pitchside runs list --stage eval 查看评估",
        )
    metrics = read_json(folder / METRICS)
    name, _, ref_version = metrics["dataset"].partition("@")
    version = find_version(name, ref_version)
    ids = set(version.split().ids(metrics["part"]))
    samples = [s for s in version.samples() if s.id in ids]
    predictions = {
        r["image"]: [Detection.from_dict(d) for d in r["detections"]]
        for r in read_jsonl(folder / PREDICTIONS)
    }
    images = (
        (version.path / version.info["export"]["data_yaml"]).parent / metrics["part"] / "images"
    )
    return metrics, folder, samples, predictions, images


def error_report(ref: str, *, conf: float, per_kind: int = 4) -> tuple[dict[str, Any], Path]:
    """做错误分析：统计写进 errors/summary.json，每种错误画几张样例图。返回（统计，errors 目录）。"""
    metrics, folder, samples, predictions, images = load_evaluation(ref)
    classes = list(metrics["per_class"])
    errors = analyze(samples, predictions, conf=conf)
    summary = summarize(errors, classes)
    names = _display_names(metrics["dataset"].partition("@")[0], classes)
    out = folder / ERRORS_DIR
    summary["samples"] = {}
    for kind in KINDS:
        chosen = worst_samples(errors, kind, per_kind)
        summary["samples"][kind] = [f"{ERRORS_DIR}/{kind}/{_flat(s)}" for s in chosen]
        for sample_id in chosen:
            draw_boxes(
                images / sample_id,
                _boxes(errors, sample_id, samples, names),
                out / kind / _flat(sample_id),
            )
    summary.update(conf=conf, font=str(find_font() or ""))
    write_json(out / "summary.json", summary)
    return summary, out


def _boxes(
    errors: list[ErrorItem], sample_id: str, samples, names: dict[str, str]
) -> list[DrawBox]:
    """一张样例图上要画的框：真实框用绿色，错误用红色，标签写清是什么错。"""
    sample = next(s for s in samples if s.id == sample_id)
    boxes = [DrawBox(tuple(o.box.to_list()), names[o.cls], "#2e7d32") for o in sample.objects]
    for e in errors:
        if e.sample != sample_id or e.kind == "missed":
            continue
        label = f"{KIND_TEXT[e.kind]} {names[e.cls]} {e.score:.2f}"
        if e.truth:
            label += f"（其实是{names[e.truth]}）"
        boxes.append(DrawBox(e.box, label, "#c62828"))
    boxes += [
        DrawBox(e.box, f"漏检 {names[e.cls]}", "#ef6c00")
        for e in errors
        if e.sample == sample_id and e.kind == "missed"
    ]
    return boxes


def _display_names(dataset: str, classes: list[str]) -> dict[str, str]:
    """类别的显示名（数据集配置里的 display_names）。没有中文字体时用类别名，免得画成方框。"""
    if find_font() is None:
        return {c: c for c in classes}
    try:
        display = load_dataset_config(dataset).display_names
    except PitchsideError:
        display = {}
    return {c: display.get(c, c) for c in classes}


def _flat(sample_id: str) -> str:
    """样本身份里的子目录换成下划线，样例图都放在同一层。"""
    return sample_id.replace("/", "__")

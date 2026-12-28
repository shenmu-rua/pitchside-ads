"""导出器表 EXPORTERS 与导出器约定（ADR 0027）。

把训练出的模型转换成别的格式（ONNX、TensorRT 引擎……），让它能离开训练环境运行、跑得更快。
导出也是关于模型的知识，所以导出器和预测器一样放在模型归档模块里。约定只有一个方法：

    export(out) -> Exported      在 out 目录里导出，交回导出的文件和实际用的参数

导出器是类，用 @EXPORTERS.register 登记；__init__ 的第一个参数是模型（ModelEntry），其余参数写在 * 之后。
它还要声明能导出哪些预测器的模型（accepts）：demo 训练的模型没有真正的权重，导不出 ONNX。

导出先写进 exports/ 下的临时目录，成功之后才移进 exports/：导出到一半失败，不会留下半个文件。
导出结果和模型的来历待在同一个训练运行里，记进模型说明的 exports。
"""

from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.registry import Registry, import_all
from pitchside_ads.models.catalog import EXPORTS_DIR, ModelEntry, add_export
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS, load_predictor

EXPORTERS = Registry("导出器")


class ExportError(PitchsideError):
    """这个模型不能导出成这种格式，或者需要的库、硬件不具备。"""


@dataclass(frozen=True)
class Exported:
    """导出器交回的东西。

    Attributes:
        path: 导出的文件（在临时目录里），它的文件名就是最终的文件名。
        params: 实际用的参数，例如 {"imgsz": 320, "opset": 17}。
        tools: 用到的工具和版本，例如 {"ultralytics": "8.4.237", "onnx": "1.23.2"}。
        device: 导出时的运行环境；只有和硬件绑定的格式（TensorRT 引擎）才有。
    """

    path: Path
    params: dict[str, Any]
    tools: dict[str, str] = field(default_factory=dict)
    device: dict[str, str] = field(default_factory=dict)


class Exporter(Protocol):
    """导出器约定。"""

    def export(self, out: Path) -> Exported:
        """在 out 目录里导出。"""
        ...


def run_export(entry: ModelEntry, fmt: str, **params: Any) -> dict[str, Any]:
    """把模型导出成 fmt 格式，返回写进模型说明的导出记录。

    Raises:
        NotRegisteredError: 没有这种格式的导出器。
        ExportError: 模型的预测器不在导出器能处理的范围内，或者需要的库没装。
        ConfigError: 参数不对。
        导出器抛出的任何错误：临时目录照样清理，不留下半个文件，也不写导出记录。
    """
    meta = EXPORTERS.entry(fmt).meta
    if entry.card.task not in meta.get("tasks", ("detect",)):
        raise ExportError(
            f"{fmt} 导出器未声明支持 {entry.card.task} 的输出与核对，请选择匹配任务的导出器"
        )
    accepts = meta.get("accepts", ())
    if entry.card.predictor not in accepts:
        raise ExportError(
            f"模型 {entry.card.ref} 用的预测器是“{entry.card.predictor or '（没有写）'}”，{fmt} 导出器只能导出 {'、'.join(accepts)} 的模型",
            hint="demo 训练的模型没有真正的权重；用 Ultralytics 训练的模型才能导出",
        )
    missing = EXPORTERS.missing(fmt)
    if missing:
        extra = meta.get("extra", "")
        raise ExportError(
            f"导出 {fmt} 需要 {'、'.join(missing)}，当前环境没有安装",
            hint=f"执行 uv sync --extra {extra}" if extra else f"安装 {'、'.join(missing)}",
        )
    checked = EXPORTERS.check_params(fmt, params, where=f"导出器 {fmt} 的参数")
    exporter = EXPORTERS.get(fmt)(entry, **checked)
    folder = entry.dir / EXPORTS_DIR
    tmp = folder / f".tmp-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True)
    try:
        result = exporter.export(tmp)
        dest = folder / result.path.name
        result.path.replace(dest)  # 同一个文件名重新导出时，覆盖原来的文件
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    record = {
        "format": fmt,
        "file": f"{EXPORTS_DIR}/{dest.name}",
        "md5": hash_file(dest, "md5"),
        "params": result.params,
        "tools": result.tools,
        "device": result.device,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    add_export(entry, record)
    return record


def compare_predictions(
    reference: list[list[Detection]], candidate: list[list[Detection]], *, iou: float = 0.5
) -> dict[str, Any]:
    """比较两组预测（同一批图片）：同类别、IoU 不低于 iou 的框一对一配对，统计配上多少、框偏了多少、置信度差多少。"""
    matched, shifts, score_diffs = 0, [], []
    for ref, cand in zip(reference, candidate, strict=True):
        pairs = sorted(
            (
                (_iou(a.box, b.box), i, j)
                for i, a in enumerate(ref)
                for j, b in enumerate(cand)
                if a.cls == b.cls
            ),
            reverse=True,
        )
        used_a, used_b = set(), set()
        for value, i, j in pairs:
            if value < iou:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            matched += 1
            shifts.append(max(abs(p - q) for p, q in zip(ref[i].box, cand[j].box, strict=True)))
            score_diffs.append(abs(ref[i].score - cand[j].score))
    total_ref, total_cand = sum(map(len, reference)), sum(map(len, candidate))
    return {
        "images": len(reference),
        "reference_boxes": total_ref,
        "candidate_boxes": total_cand,
        "matched": matched,
        "matched_ratio": round(matched / max(total_ref, total_cand, 1), 4),
        "max_shift_px": round(max(shifts, default=0.0), 2),
        "mean_shift_px": round(sum(shifts) / len(shifts), 2) if shifts else 0.0,
        "max_score_diff": round(max(score_diffs, default=0.0), 4),
    }


def check_export(
    entry: ModelEntry, record: dict[str, Any], images: list[Path], *, conf: float = 0.25
) -> dict[str, Any]:
    """导出后核对：同一批图片，原模型（模型说明里的预测器）和导出的模型各预测一遍，比较结果，写进导出记录。

    这只是快速核对“导出有没有出错”；精度要用 pitchside eval run --predictor 重新评估一遍才算数。
    """
    predictor = EXPORTERS.entry(record["format"]).meta.get("predictor", record["format"])
    # 原模型也用正方形输入：和导出的固定尺寸模型看到的是同样的图，比较才有意义
    square = (
        {"rect": False}
        if "rect" in {p.name for p in PREDICTORS.params(entry.card.predictor)}
        else {}
    )
    reference = load_predictor(entry, conf=conf, **square).predict(images)
    candidate = load_predictor(entry, predictor, conf=conf, file=record["file"]).predict(images)
    result = {"conf": conf, "predictor": predictor, **compare_predictions(reference, candidate)}
    add_export(entry, {**record, "check": result})
    return result


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


import_all("pitchside_ads.models.exporters", into=EXPORTERS)  # 隔离导入：一个导出器坏了，其余照常

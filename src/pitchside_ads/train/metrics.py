"""每轮指标 metrics.csv（ADR 0021）：二次加工的原料。

每一轮写一行：各项损失、精确率、召回率、mAP50、mAP50-95、学习率、本轮耗时。想画“head 的召回率随轮次的变化”、
把两次训练的损失曲线叠在一起、找出最好的一轮，都从这里读。用带 BOM 的 CSV，Excel 直接打开不乱码，
pandas 一行就能读进来。训练框架自己的原始结果文件原样留在 framework/ 里，这里是在它之上整理出来的统一格式。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pitchside_ads.common.fileio import append_csv_row, read_csv

METRICS_CSV = "metrics.csv"
COLUMNS = (
    "epoch",
    "box_loss",
    "cls_loss",
    "dfl_loss",
    "precision",
    "recall",
    "mAP50",
    "mAP50-95",
    "mask_mAP50",
    "mask_mAP50-95",
    "seg_loss",
    "lr",
    "seconds",
    # 稠密分割没有实例 AP。单列缩放图像素指标，不复用检测器的 precision 和 recall。
    "union_iou",
    "pixel_precision",
    "pixel_recall",
    "bce_loss",
    "dice_loss",
    "encoder_lr",
)


def append_epoch(path: Path, values: Mapping[str, Any]) -> dict[str, Any]:
    """把一轮的指标追加到 metrics.csv。缺的列留空，多出的键忽略（它们在框架的原始结果里），小数保留 6 位。

    Raises:
        ValueError: 没有 epoch（训练器的缺陷）。
    """
    if "epoch" not in values:
        raise ValueError("每一轮的指标必须有 epoch")
    row = {c: _clean(values.get(c)) for c in COLUMNS}
    append_csv_row(path, row)
    return row


def read_metrics(path: Path) -> list[dict[str, float | None]]:
    """读出 metrics.csv，数字转成数，空格子是 None。"""
    return [{k: (float(v) if v != "" else None) for k, v in row.items()} for row in read_csv(path)]


def best_epoch(
    rows: list[dict[str, float | None]], key: str = "mAP50-95"
) -> dict[str, float | None] | None:
    """按某个指标找出最好的一轮（值最大的那一轮）；没有记录时返回 None。"""
    scored = [r for r in rows if r.get(key) is not None]
    return max(scored, key=lambda r: r[key]) if scored else None


def _clean(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 6)
    return value

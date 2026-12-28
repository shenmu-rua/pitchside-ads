"""推理阈值从哪里来（ADR 0026）：只能在模型训练所用数据集版本的验证集上选。

测试集只用来报告最终指标：在测试集上挑阈值，测试集就参与了调参，报告出来的指标偏乐观，而且再也说不清偏了多少。
换了数据集的评估（--allow-other-data）同样不能拿来定阈值：那是另一份数据上的分布。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.models.catalog import find_model

THRESHOLD_PART = "val"


class ThresholdSourceError(PitchsideError):
    """这次评估不能用来定推理阈值。"""


def check_threshold_source(metrics: Mapping[str, Any]) -> None:
    """确认一次评估可以用来写回推理阈值：验证集，并且是模型训练所用的那个数据集版本。

    Args:
        metrics: 评估的 metrics.json 内容（含 model、dataset、part）。

    Raises:
        ThresholdSourceError: 用的不是验证集，或者不是训练所用的数据集版本。
    """
    hint = (
        f"先执行 pitchside eval run {metrics.get('model', '<模型>')} --part {THRESHOLD_PART}，"
        "再对那次评估执行 pitchside eval errors <评估> --apply-thresholds；测试集只用来报告最终指标"
    )
    part = metrics.get("part")
    if part != THRESHOLD_PART:
        raise ThresholdSourceError(
            f"这次评估用的是 {part}，推理阈值只能在验证集（{THRESHOLD_PART}）上选", hint=hint
        )
    card = find_model(str(metrics["model"])).card
    if metrics.get("simulated", metrics.get("predictor") == "demo") and not card.simulated:
        raise ThresholdSourceError("模拟评估不能为正式模型设置阈值", hint=hint)
    trained_on = card.dataset
    if metrics.get("dataset") != trained_on:
        raise ThresholdSourceError(
            f"这次评估用的数据集版本是 {metrics.get('dataset')}，模型是在 {trained_on} 上训练的",
            hint=hint,
        )

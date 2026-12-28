"""按比赛固定场景，测试中同时保留独立的同场景和跨场景样本。"""

from __future__ import annotations

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.split.match_groups import assign, freeze_key
from pitchside_ads.data.split.registry import SPLITTERS


@SPLITTERS.register(
    "match-scene",
    description="训练和验证只含参考场景，独立测试覆盖参考与迁移场景",
    freeze_key=freeze_key,
    strict_test=True,
)
def split_match_scene(
    samples: list[Sample],
    *,
    scenes: tuple[tuple[str, str, str], ...] = (),
    reference: str = "day",
    transfer: str = "night",
) -> dict[str, str]:
    """每行给出比赛、场景、划分。训练和验证不能使用迁移场景。"""
    if (
        not reference.strip()
        or not transfer.strip()
        or reference.strip().casefold() == transfer.strip().casefold()
    ):
        raise ConfigError("参考场景与迁移场景必须非空且不同")
    parts = {}
    tests = set()
    for g, scene, part in scenes:
        if g in parts or scene not in (reference, transfer):
            raise ConfigError(f"{g} 的比赛重复或场景无效")
        if scene == transfer and part != "test":
            raise ConfigError("迁移场景只允许用于独立测试")
        if part == "test":
            tests.add(scene)
        parts[g] = part
    if tests != {reference, transfer}:
        raise ConfigError("测试必须同时包含独立的参考场景和迁移场景比赛")
    return assign(samples, parts)

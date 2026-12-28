"""独立开发数据按首层比赛目录分组，拒绝重分公开数据的历史分区。"""

from __future__ import annotations

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import PARTS, Sample
from pitchside_ads.data.core.origin import source_part


def match_id(name: str) -> str:
    match, sep, _ = name.partition("/")
    if not sep or not match.strip() or source_part(name) is not None:
        raise ConfigError(f"{name} 需采用独立开发数据的 比赛/帧 路径，不得重分已有分区")
    return match


def freeze_key(params: dict):
    """把冻结约束交给平台的组校验。"""
    return match_id


def games(samples: list[Sample]) -> set[str]:
    groups = {match_id(s.id) for s in samples}
    if len(groups) != len({g.casefold() for g in groups}) or len(samples) != len(
        {s.id.casefold() for s in samples}
    ):
        raise ConfigError("比赛或样本身份重复，含大小写冲突")
    return groups


def assign(samples: list[Sample], parts: dict[str, str]) -> dict[str, str]:
    if games(samples) != set(parts):
        raise ConfigError("比赛清单和样本目录必须完全一致")
    if set(parts.values()) != set(PARTS):
        raise ConfigError("每次必须有独立的 train、val、test 比赛")
    return {s.id: parts[match_id(s.id)] for s in samples}

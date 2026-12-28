"""按首层比赛目录生成稳定的 k 折交叉验证划分。"""

from __future__ import annotations

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.split.match_groups import assign, freeze_key, games
from pitchside_ads.data.split.ratios import unit
from pitchside_ads.data.split.registry import SPLITTERS


@SPLITTERS.register(
    "kfold",
    description="开发比赛 k 折，按比赛稳定哈希或显式固定折号",
    freeze_key=freeze_key,
    strict_test=True,
)
def split_kfold(
    samples: list[Sample],
    *,
    folds: int = 5,
    fold: int = 0,
    salt: str = "",
    fold_map: tuple[tuple[str, int], ...] = (),
) -> dict[str, str]:
    """当前折用作测试，下一折用于验证。新增比赛不改变其它比赛的哈希折号。"""
    if not 3 <= folds <= len(samples) or not 0 <= fold < folds:
        raise ConfigError("必须有至少 3 折，当前折号从 0 到 folds-1")
    groups = games(samples)
    if len(groups) < folds:
        raise ConfigError("独立比赛数少于折数")
    if fold_map:
        buckets = dict(fold_map)
        if salt or len(buckets) != len(fold_map) or set(buckets) != groups:
            raise ConfigError("手工 fold_map 必须唯一覆盖所有比赛，且不能再指定 salt")
    else:
        buckets = {g: int(unit(g, salt) * folds) for g in groups}
    if set(buckets.values()) != set(range(folds)):
        raise ConfigError("存在空折或无效折号，请在开发阶段固定覆盖全部比赛的 fold_map")
    parts = {
        g: "test" if x == fold else "val" if x == (fold + 1) % folds else "train"
        for g, x in buckets.items()
    }
    return assign(samples, parts)

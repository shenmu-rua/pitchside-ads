"""按比赛的含时区起止时间划分，跨边界比赛不拆帧。"""

from __future__ import annotations

from datetime import datetime

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.split.match_groups import assign, freeze_key
from pitchside_ads.data.split.registry import SPLITTERS


def _instant(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
        if "T" in value and parsed.tzinfo is not None:
            return parsed
    except ValueError:
        pass
    raise ConfigError(f"请填写含时区的 ISO 日期时间，收到 {value!r}")


@SPLITTERS.register(
    "match-time",
    description="独立比赛按 UTC 时间边界分配，拒绝跨界比赛",
    freeze_key=freeze_key,
    strict_test=True,
)
def split_match_time(
    samples: list[Sample],
    *,
    windows: tuple[tuple[str, str, str], ...] = (),
    val_from: str = "",
    test_from: str = "",
) -> dict[str, str]:
    """每场给出第一帧和末帧的绝对时间，末帧计入该场。"""
    val, test = _instant(val_from), _instant(test_from)
    if not val < test:
        raise ConfigError("验证起点必须早于测试起点")
    parts = {}
    for g, start, end in windows:
        lo, hi = _instant(start), _instant(end)
        if g in parts or hi < lo:
            raise ConfigError(f"{g} 的比赛重复或结束早于开始")
        if lo < val <= hi or lo < test <= hi:
            raise ConfigError(f"{g} 比赛跨越时间边界，不允许拆开")
        parts[g] = "train" if hi < val else "val" if hi < test else "test"
    return assign(samples, parts)

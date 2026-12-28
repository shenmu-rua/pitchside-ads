"""preset 划分：沿用数据自带的划分。

下载来的数据集常常已经分好了 train、valid、test。重新划分会带来两个麻烦：原来的测试图进了训练集，
你的结果就不能和别人在同一份测试集上报的结果比；同一张原图的几个增强版本，发布者本来放在同一份里，也会被拆开。
"""

from __future__ import annotations

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.core.origin import source_part
from pitchside_ads.data.split.registry import SPLITTERS


@SPLITTERS.register("preset", description="沿用数据自带的划分：身份里的 train、valid、test 目录")
def split_preset(samples: list[Sample]) -> dict[str, str]:
    """每个样本留在它原来的那一份。没有参数：比例由数据自己决定。

    Returns:
        样本身份 → "train" / "val" / "test"。

    Raises:
        ConfigError: 有样本看不出原来属于哪一份。不替它猜。
    """
    result: dict[str, str] = {}
    unknown: list[str] = []
    for sample in samples:
        part = source_part(sample.id)
        if part is None:
            unknown.append(sample.id)
        else:
            result[sample.id] = part
    if unknown:
        raise ConfigError(
            f"有 {len(unknown)} 个样本看不出原来属于哪一份，例如 {unknown[0]}",
            hint="preset 要求每张图都在 train、valid、test 这样的目录里；没有自带划分的数据用 hash 等方法",
        )
    return result

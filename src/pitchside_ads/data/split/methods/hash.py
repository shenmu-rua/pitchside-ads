"""hash 划分（默认）：每个样本的去向只取决于它自己的身份。

新增数据时，老样本算出的值不变，去向也不变；样本的先后顺序也不影响结果。代价是比例只是近似的：
样本越多，三份的实际比例越接近设定的比例，所以版本记录里要写出实际数量。
"""

from __future__ import annotations

from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.split.ratios import check_ratios, part_of, unit
from pitchside_ads.data.split.registry import SPLITTERS


@SPLITTERS.register("hash", description="按样本身份的哈希值决定去向：新增数据不影响老样本（默认）")
def split_hash(
    samples: list[Sample],
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    salt: str = "",
) -> dict[str, str]:
    """按样本身份的稳定数值划分。

    Args:
        samples: 要划分的样本。
        ratios: 训练、验证、测试的比例。
        salt: 加进哈希的一段文字；换一个 salt 就是另一种同样稳定的划分。

    Returns:
        样本身份 → "train" / "val" / "test"。
    """
    check_ratios(ratios)
    return {s.id: part_of(unit(s.id, salt), ratios) for s in samples}

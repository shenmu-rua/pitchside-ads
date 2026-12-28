"""random 划分：固定种子的随机划分，只作对照。

固定种子保证的是“同样的输入得到同样的划分”。可数据是会变的：哪怕只多了十几张图，洗牌的结果就整体改变，
老样本在训练集和测试集之间乱跳。比例是精确的，这是它唯一的优点。
"""

from __future__ import annotations

import random

from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.split.ratios import check_ratios
from pitchside_ads.data.split.registry import SPLITTERS


@SPLITTERS.register(
    "random", description="固定种子的随机划分：比例精确，但新增数据会让老样本换位置（对照用）"
)
def split_random(
    samples: list[Sample],
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> dict[str, str]:
    """按样本身份排序后用固定种子洗牌，前一段进训练集，中间进验证集，其余进测试集。

    Args:
        samples: 要划分的样本。
        ratios: 训练、验证、测试的比例。
        seed: 随机种子。

    Returns:
        样本身份 → "train" / "val" / "test"。
    """
    check_ratios(ratios)
    ids = sorted(s.id for s in samples)  # 先排序：结果与传入的顺序无关
    random.Random(seed).shuffle(ids)
    n_train = round(len(ids) * ratios[0])
    n_val = round(len(ids) * ratios[1])
    parts = ["train"] * n_train + ["val"] * n_val + ["test"] * (len(ids) - n_train - n_val)
    return dict(zip(ids, parts, strict=True))

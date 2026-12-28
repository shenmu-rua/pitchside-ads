"""stratified 划分：按类别分层，让每一份里各类目标的比例接近。

检测任务的一张图里往往有好几个类别，不能像分类任务那样按“这张图的类别”分层。这里用迭代分层的思路
（多标签分层的常用近似算法）：

1. 先算出每一份“还想要”多少张图、每一类“还想要”多少张含它的图（都按比例算）；
2. 每一轮挑出剩下的样本里最稀少的那个类别，把含它的样本逐个分给“最想要这一类”的那一份
   （一样想要时，给总体上最想要的那一份），分完就从“还想要”里扣掉；
3. 带类别的样本分完之后，没有目标的样本按“总体上还想要多少”分配。

小类先分，是因为小类的样本最少、最难分匀；大类样本多，留到后面也容易补齐。
它不保证新增数据时老样本不动：需要稳定性时用 hash 或 group。
"""

from __future__ import annotations

import random
from collections import Counter

from pitchside_ads.data.core.model import PARTS, Sample
from pitchside_ads.data.split.ratios import check_ratios
from pitchside_ads.data.split.registry import SPLITTERS


@SPLITTERS.register(
    "stratified", description="按类别分层：每一份里各类目标的比例接近，小类不会落空"
)
def split_stratified(
    samples: list[Sample],
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> dict[str, str]:
    """迭代分层划分。

    Args:
        samples: 要划分的样本。
        ratios: 训练、验证、测试的比例。
        seed: 随机种子，决定同一类里样本的先后顺序；同样的输入和种子，结果相同。

    Returns:
        样本身份 → "train" / "val" / "test"。
    """
    check_ratios(ratios)
    order = sorted(samples, key=lambda s: s.id)  # 先排序：结果与传入的顺序无关
    random.Random(seed).shuffle(order)
    labels = {s.id: {o.cls for o in s.objects} for s in order}
    parts = [p for p, r in zip(PARTS, ratios, strict=True) if r > 0]  # 比例为 0 的份不参与
    rate = dict(zip(PARTS, ratios, strict=True))
    totals = Counter(c for s in order for c in labels[s.id])
    want = {p: rate[p] * len(order) for p in parts}  # 每一份还想要多少张图
    want_cls = {
        p: {c: rate[p] * n for c, n in totals.items()} for p in parts
    }  # 每一份每一类还想要多少

    assignment: dict[str, str] = {}

    def give(sample_id: str, part: str) -> None:
        assignment[sample_id] = part
        want[part] -= 1
        for c in labels[sample_id]:
            want_cls[part][c] -= 1

    remaining = [s.id for s in order if labels[s.id]]
    while remaining:
        left = Counter(c for i in remaining for c in labels[i])
        rarest = min(left, key=lambda c: (left[c], c))  # 剩下的样本里最稀少的类别
        for sample_id in [i for i in remaining if rarest in labels[i]]:
            give(sample_id, max(parts, key=lambda p: (want_cls[p][rarest], want[p])))
        remaining = [i for i in remaining if i not in assignment]
    for s in order:  # 没有目标的样本
        if s.id not in assignment:
            give(s.id, max(parts, key=lambda p: want[p]))
    return assignment

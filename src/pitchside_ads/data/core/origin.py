"""从样本身份里认出数据原来的来历：自带的划分、Roboflow 的增强版本（ADR 0015）。

D2 把下载时就分好的 train、valid、test 留在身份的目录里，把文件名原样留着，没有另外记录。
这里只负责“认出来”，要不要沿用由划分决定。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from pitchside_ads.data.core.model import PARTS

_NAMES = {"training": "train", "valid": "val", "validation": "val", "testing": "test"}
_YEAR = re.compile(r"\d{4}$")  # COCO 的 train2017、val2017


def source_part(sample_id: str) -> str | None:
    """这张图原来属于哪一份：看身份里的目录名，train、valid、test 和它们的常见写法都认；认不出返回 None。

    只认整个目录名：testing-area、文件名 train.jpg 都不算。
    """
    for folder in sample_id.lower().split("/")[:-1]:
        name = _YEAR.sub("", folder)
        name = _NAMES.get(name, name)
        if name in PARTS:
            return name
    return None


def own_split(sample_ids: Iterable[str]) -> dict[str, int]:
    """数据自带的划分：每一份有几张。有一张认不出，或者全在同一份里，就不算自带划分，返回空字典。"""
    counts = Counter(source_part(i) for i in sample_ids)
    if None in counts or len(counts) < 2:
        return {}
    return {part: counts[part] for part in PARTS if counts[part]}


def original_name(sample_id: str) -> str | None:
    """Roboflow 导出时，一张原图会变成几张增强过的图：cam1_0001_jpg.rf.5f3a….jpg，.rf. 之前是原图的名字。

    返回原图的名字；不是这种文件名时返回 None。
    """
    name, mark, _ = sample_id.rsplit("/", 1)[-1].partition(".rf.")
    return name if mark else None

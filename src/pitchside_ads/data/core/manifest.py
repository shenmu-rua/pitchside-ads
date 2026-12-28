"""样本清单 manifest.jsonl 与划分 split.json：统一表示和划分结果落盘的形式（ADR 0013、0015）。

样本清单一行一个样本，按样本身份排序；划分也按样本身份排序。排序保证同样的内容总是写出逐字节相同的文件。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path

from pitchside_ads.common.fileio import iter_jsonl, read_json, read_jsonl, write_json, write_jsonl
from pitchside_ads.data.core.model import Sample, Split

MANIFEST = "manifest.jsonl"  # 样本清单的文件名
SPLIT = "split.json"  # 划分的文件名


def write_manifest(path: Path, samples: Iterable[Sample]) -> int:
    """按样本身份排序后，原子地写出样本清单，返回样本数。

    Raises:
        ValueError: 有两个样本的身份相同。样本身份由读取器生成，重复说明读取器有缺陷。
    """
    ordered = sorted(samples, key=lambda s: s.id)
    for prev, cur in pairwise(ordered):  # 排好序之后，重复的身份一定相邻
        if prev.id == cur.id:
            raise ValueError(f"样本身份重复：{cur.id}")
    return write_jsonl(path, (s.to_dict() for s in ordered))


def read_manifest(path: Path) -> list[Sample]:
    """读出样本清单，按文件里的顺序（也就是样本身份的顺序）返回。"""
    return [Sample.from_dict(row) for row in read_jsonl(path)]


def iter_manifest(path: Path) -> Iterator[Sample]:
    """逐个读出样本清单里的样本：每次只有一个样本在内存里，数据再大也不怕。"""
    for row in iter_jsonl(path):
        yield Sample.from_dict(row)


def write_split(path: Path, split: Split) -> None:
    """原子地写出划分。"""
    write_json(path, split.to_dict())


def read_split(path: Path) -> Split:
    """读出划分。"""
    return Split.from_dict(read_json(path))

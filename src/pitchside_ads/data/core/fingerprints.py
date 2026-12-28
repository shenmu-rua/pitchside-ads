"""数据集的分层指纹（ADR 0016）。

“怎么算哈希”是通用的，在基础层 common/fingerprint.py；“数据集的指纹由哪些东西组成”是数据知识，在这里。
每一层回答一个问题：

| 指纹 | 由什么算出 | 回答的问题 |
| --- | --- | --- |
| 原始指纹 | 原始数据目录里每个文件的路径、大小、内容哈希 | 原始数据有没有被动过 |
| 数据集指纹 | 样本清单（样本身份、尺寸、标注） | 样本和标注是不是同一批 |
| 划分指纹 | 每个样本属于哪一份 | 是不是同一个划分 |
| 处理指纹 | 原始指纹 + 处理设置 + 处理逻辑的版本号 | 已有的处理结果能不能直接复用 |
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pitchside_ads.common.fingerprint import HashCache, fingerprint_folder, fingerprint_of
from pitchside_ads.data.core.model import Sample, Split


def raw_fingerprint(src: Path, cache: HashCache | None = None) -> str:
    """原始指纹：原始数据目录里全部文件（图片和标注）的指纹。任何一个文件被改动、改名、增删，它都会变。

    给出 cache 时，大小和修改时间都没变的文件直接用缓存的哈希：几万张图里只新增了几十张时，
    只有这几十张需要真正去读。
    """
    return fingerprint_folder(src, cache)


def dataset_fingerprint(samples: Iterable[Sample]) -> str:
    """数据集指纹：样本清单的内容（与样本的先后顺序无关）。"""
    return fingerprint_of([s.to_dict() for s in sorted(samples, key=lambda s: s.id)])


def split_fingerprint(split: Split) -> str:
    """划分指纹：只看每个样本属于哪一份。方法和参数不同但分法完全一样，就是同一个划分。"""
    return fingerprint_of(split.to_dict()["assignment"])


def processed_fingerprint(raw: str, settings: Mapping[str, Any], pipeline_version: int) -> str:
    """处理指纹：原始数据、处理设置、处理逻辑三者都没变，处理结果就一定相同，可以直接复用。

    Args:
        raw: 原始指纹。
        settings: 影响处理结果的全部设置（格式、类别表、划分方法与参数……），由调用者整理。
        pipeline_version: 处理逻辑的版本号；处理代码的行为变了就要加一，旧版本才不会被误用。
    """
    return fingerprint_of({"raw": raw, "settings": dict(settings), "pipeline": pipeline_version})

"""只读快照：检查时数据的样子（ADR 0019）。

检查不在各个检查项之间传递一个样本列表：列表谁都能改，也必须一次性全部读进内存。检查面对的是快照：
样本清单写在一个文件里，快照每次只读出一个样本交出去（生成器），用完就丢；样本对象是不可修改的 frozen 数据类，
检查项只能读、不能改，想改只能在报告里提出建议动作，由清洗统一执行。快照有指纹，报告里写上它，
这份报告对应的就是那一刻的数据。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.data.core.fingerprints import dataset_fingerprint
from pitchside_ads.data.core.manifest import MANIFEST, iter_manifest, write_manifest
from pitchside_ads.data.core.model import Sample


class Snapshot:
    """检查时数据的只读视图。

    Args:
        manifest: 样本清单文件。
        images: 图片目录，样本 s 的图片是 images / s.id。
        fingerprint: 这一刻数据的指纹（样本清单加上原始数据），写进报告。
    """

    def __init__(self, manifest: Path, images: Path, fingerprint: str) -> None:
        self.manifest = Path(manifest)
        self.images = Path(images)
        self.fingerprint = fingerprint

    def iter_samples(self) -> Iterator[Sample]:
        """逐个产出样本：不一次读进内存，样本不可修改。"""
        yield from iter_manifest(self.manifest)

    def image_path(self, sample: Sample) -> Path:
        """样本的图片文件。"""
        return self.images / sample.id


def take_snapshot(samples: Iterable[Sample], images: Path, folder: Path, raw: str) -> Snapshot:
    """把样本写成样本清单，作为一份快照。

    Args:
        samples: 要检查的样本。
        images: 图片目录。
        folder: 快照的样本清单写在这个目录里（通常是这次运行的目录）。
        raw: 原始指纹，和数据集指纹一起组成快照的指纹。
    """
    ordered = sorted(samples, key=lambda s: s.id)
    manifest = Path(folder) / MANIFEST
    write_manifest(manifest, ordered)
    return Snapshot(
        manifest, images, fingerprint_of({"dataset": dataset_fingerprint(ordered), "raw": raw})
    )

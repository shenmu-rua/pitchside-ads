"""数据集版本（ADR 0016）：一个版本一个目录，名字是处理指纹的前 12 位。

    data/processed/<数据集>/<版本>/
    ├── dataset.json     来历：各层指纹、处理设置、划分方法与参数、计数、告警、生成它的运行
    ├── manifest.jsonl   样本清单
    ├── split.json       划分
    └── export/          训练格式

原始数据、处理设置、处理逻辑都没变时，处理指纹相同，目录已经存在，直接复用。版本目录先写在临时位置，
写完整后一次改名：目录要么不存在，要么完整，中途失败不会留下半个版本。版本属于 core：
它是数据模块对外交付的东西，训练和评估都要读取并核对它。
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import HashCache, fingerprint_folder, hash_file, short_id
from pitchside_ads.common.paths import processed_dir
from pitchside_ads.data.core.fingerprints import (
    dataset_fingerprint,
    processed_fingerprint,
    raw_fingerprint,
    split_fingerprint,
)
from pitchside_ads.data.core.manifest import (
    MANIFEST,
    SPLIT,
    read_manifest,
    read_split,
    write_manifest,
    write_split,
)
from pitchside_ads.data.core.model import Sample, Split

DATASET_JSON = "dataset.json"  # 版本的来历
EXPORT = "export"  # 训练格式放在这个子目录里


class VersionNotFoundError(PitchsideError):
    """找不到指定的数据集版本。"""


class VersionCheckError(PitchsideError):
    """数据集版本核对没有通过：生成之后被改动过，或者原始数据变了。"""


@dataclass(frozen=True)
class DatasetVersion:
    """一个数据集版本。

    Attributes:
        dataset: 数据集名。
        version: 版本编号（处理指纹的前 12 位）。
        path: 版本目录。
        info: dataset.json 的内容。
    """

    dataset: str
    version: str
    path: Path
    info: dict[str, Any]

    def samples(self) -> list[Sample]:
        """读出这个版本的样本清单。"""
        return read_manifest(self.path / MANIFEST)

    def split(self) -> Split:
        """读出这个版本的划分。"""
        return read_split(self.path / SPLIT)


def load_version(dataset: str, version: str) -> DatasetVersion:
    """读取一个完整的版本。

    Raises:
        VersionNotFoundError: 目录不存在，或者没有 dataset.json（不是完整的版本）。
    """
    path = processed_dir(dataset) / version
    if not (path / DATASET_JSON).is_file():
        raise VersionNotFoundError(f"数据集 {dataset} 没有版本 {version}", hint=_choices(dataset))
    return DatasetVersion(dataset, version, path, read_json(path / DATASET_JSON))


def list_versions(dataset: str) -> list[DatasetVersion]:
    """数据集的全部版本，新的在前。临时目录和不完整的目录不算。"""
    root = processed_dir(dataset)
    if not root.is_dir():
        return []
    found = [
        DatasetVersion(dataset, d.name, d, read_json(d / DATASET_JSON))
        for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / DATASET_JSON).is_file()
    ]
    return sorted(found, key=lambda v: (v.info.get("created_at", ""), v.version), reverse=True)


def find_version(dataset: str, ref: str) -> DatasetVersion:
    """按完整编号或编号的前几位找到版本（前几位必须唯一）。

    Raises:
        VersionNotFoundError: 找不到，或者前几位匹配到不止一个版本。
    """
    matches = [v for v in list_versions(dataset) if v.version.startswith(ref)] if ref else []
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise VersionNotFoundError(f"“{ref}”匹配到 {len(matches)} 个版本", hint="多写几位编号")
    raise VersionNotFoundError(f"数据集 {dataset} 没有版本 {ref}", hint=_choices(dataset))


def write_version(
    dataset: str,
    processed_fp: str,
    *,
    samples: list[Sample],
    split: Split,
    info: dict[str, Any],
    build_export: Callable[[Path], None],
) -> tuple[DatasetVersion, bool]:
    """生成一个版本；同一个处理指纹的版本已经存在时直接复用。

    Args:
        dataset: 数据集名。
        processed_fp: 处理指纹，决定版本编号。
        samples: 样本。
        split: 划分。
        info: 要写进 dataset.json 的来历（处理设置、计数、告警、生成它的运行等）；
            其中的 fingerprints 会补上数据集、划分、处理和导出四个指纹。
        build_export: 在给定的目录里写出训练格式。版本属于 core，不认识具体的格式，所以由调用者提供。

    Returns:
        （版本，是否新建）。已经存在时为 False，build_export 不会被调用。
    """
    version = short_id(processed_fp)
    dst = processed_dir(dataset) / version
    if (dst / DATASET_JSON).is_file():
        return load_version(dataset, version), False
    tmp = dst.with_name(f".{version}.tmp-{os.getpid()}")  # 临时目录以 . 开头：列版本时会被跳过
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        write_manifest(tmp / MANIFEST, samples)
        write_split(tmp / SPLIT, split)
        build_export(tmp / EXPORT)
        record = {
            "dataset": dataset,
            "version": version,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            **info,
        }
        record["fingerprints"] = {
            **info.get("fingerprints", {}),
            "dataset": dataset_fingerprint(samples),
            "split": split_fingerprint(split),
            "processed": processed_fp,
            "export": fingerprint_folder(tmp / EXPORT),
        }
        write_json(tmp / DATASET_JSON, record)
        tmp.rename(dst)  # 一次改名：版本目录要么不存在，要么完整
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # 删的是自己刚写的临时目录，不涉及任何已有的版本
        raise
    return DatasetVersion(dataset, version, dst, record), True


def verify_version(
    v: DatasetVersion,
    *,
    deep: bool = False,
    raw: Path | None = None,
    cache: HashCache | None = None,
) -> list[str]:
    """核对一个版本有没有被改动过，返回发现的问题（没有问题时为空列表）。

    平时只重算样本清单和划分的指纹（很快）；deep 为 True 时还逐个文件重算导出目录的指纹，
    给出 raw 时再重算原始数据的指纹，看原始数据后来有没有被动过。原始数据的文件哈希可以用 cache。
    """
    fps = v.info.get("fingerprints", {})
    problems = []
    if v.info.get("dataset") != v.dataset or v.info.get("version") != v.version:
        problems.append("dataset.json 与数据集名称或版本目录不一致")
    if not isinstance(fps, dict) or not isinstance(v.info.get("pipeline_version", 0), int):
        return [*problems, "版本指纹或流水线编号格式错误"]
    if v.info.get("pipeline_version", 0) >= 3:
        quality = v.path / "quality.json"
        if not quality.is_file() or hash_file(quality) != fps.get("quality"):
            problems.append("quality.json 缺失或与发布时不一致")
    if "pipeline_version" in v.info:
        if not isinstance(fps.get("raw"), str) or not isinstance(v.info.get("settings"), dict):
            return [*problems, "原始指纹或处理配置缺失"]
        expected = processed_fingerprint(fps["raw"], v.info["settings"], v.info["pipeline_version"])
        if expected != fps.get("processed") or short_id(expected) != v.version:
            problems.append("数据集处理配置与版本编号不一致")
    for name in (MANIFEST, SPLIT):
        if not (v.path / name).is_file():
            problems.append(f"缺少 {name}")
    if not problems:
        if dataset_fingerprint(v.samples()) != fps.get("dataset"):
            problems.append(f"{MANIFEST} 与生成时不一致（数据集指纹变了）")
        if split_fingerprint(v.split()) != fps.get("split"):
            problems.append(f"{SPLIT} 与生成时不一致（划分指纹变了）")
    if deep and fingerprint_folder(v.path / EXPORT) != fps.get("export"):
        problems.append(f"{EXPORT}/ 里的文件与生成时不一致（导出指纹变了）")
    if deep and raw is not None and raw_fingerprint(raw, cache) != fps.get("raw"):
        problems.append("原始数据与生成这个版本时不一样（原始指纹变了）")
    return problems


def _choices(dataset: str) -> str:
    """提示里列出已有的版本。"""
    names = [v.version for v in list_versions(dataset)]
    return f"已有的版本：{'、'.join(names)}" if names else "这个数据集还没有任何版本"

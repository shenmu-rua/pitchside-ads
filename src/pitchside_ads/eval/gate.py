"""评估前的关口（ADR 0025）：模型、数据、类别表都要对得上。

- 权重的 md5 和模型说明里记的一致：权重没被换过；
- 数据集版本核对通过：数据没被改过；
- 模型的类别表和数据集的类别表逐项一致，顺序也一样：否则模型输出的 0 号类别会被当成另一个类；
- 默认用训练时那个数据集版本的测试集：只有它保证和训练集没有交集。确实要用别的数据（比如客户新给的一批），
  必须明确允许，并且统计这批图和训练集重叠了多少张，写进结果：看结果的人就知道这个数字要打折扣。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import HashCache, hash_file
from pitchside_ads.data.core.model import PARTS, Sample
from pitchside_ads.data.core.version import (
    DatasetVersion,
    VersionNotFoundError,
    find_version,
    list_versions,
    load_version,
    verify_version,
)
from pitchside_ads.eval.football_holdout import check_generic_split
from pitchside_ads.models.catalog import ModelEntry, find_model, verify_weights


class GateError(PitchsideError):
    """评估前的关口没有通过。

    Attributes:
        problems: 发现的全部问题，每条一句话。
    """

    def __init__(self, problems: list[str]) -> None:
        super().__init__(
            f"评估前的核对发现 {len(problems)} 个问题，评估没有开始",
            hint="按每一条的提示处理后再评估",
        )
        self.problems = problems


@dataclass(frozen=True)
class EvalTarget:
    """核对通过之后，要评估的东西。

    Attributes:
        model: 模型。
        version: 用来评估的数据集版本。
        part: 用哪一份，默认 test。
        samples: 这一份的样本（含真实标注），按样本身份排序。
        images: 这一份的图片目录：样本 s 的图片是 images / s.id。
        other_data: 用的不是训练时的数据集版本。
        overlap: 用别的数据时，与训练集内容相同的图片数；否则为 None。
    """

    model: ModelEntry
    version: DatasetVersion
    part: str
    samples: list[Sample]
    images: Path
    other_data: bool = False
    overlap: int | None = None


def check_gate(
    model: str,
    *,
    data: str | None = None,
    part: str = "test",
    allow_other_data: bool = False,
    cache: HashCache | None = None,
    generic: bool = False,
) -> EvalTarget:
    """逐项核对，全部问题一次列出；通过后返回要评估的东西。

    Args:
        model: 模型的引用、别名或显示名。
        data: 用来评估的数据集，写成“名称@版本编号”或“名称”（最新版本）；不写时用训练时的版本。
        part: 用哪一份：train、val 或 test。
        allow_other_data: 允许用训练时以外的数据集版本。
        cache: 文件哈希缓存，统计重叠时用。
        generic: 通用水平框评估，解析版本后先拦截预注册测试集。

    Raises:
        ModelNotFoundError: 找不到模型。
        GateError: 核对发现的全部问题。
    """
    entry = find_model(model)
    problems = list(verify_weights(entry))
    trained_on = entry.card.dataset
    version = _resolve(data or trained_on, problems)
    other = version is not None and f"{version.dataset}@{version.version}" != trained_on
    if other and not allow_other_data:
        problems.append(
            f"模型是在 {trained_on} 上训练的，这次要用 {version.dataset}@{version.version} 评估。"
            "提示：其他数据可能和训练集有重叠，确实要这样评估，加 --allow-other-data"
        )
    if part not in PARTS:
        problems.append(f"没有“{part}”这一份。提示：只能是 {'、'.join(PARTS)}")
    samples: list[Sample] = []
    if version is not None:
        if generic:
            check_generic_split(f"{version.dataset}@{version.version}", part)
        problems += [
            f"数据集版本 {version.dataset}@{version.version} 核对没有通过：{p}"
            for p in verify_version(version, deep=True)
        ]
        classes = list(version.info.get("settings", {}).get("classes", []))
        if classes != list(entry.card.classes):
            problems.append(
                f"类别表对不上：模型是 {list(entry.card.classes)}，数据集是 {classes}（顺序也必须一致）。"
                "提示：类别顺序不同，模型输出的编号会被当成另一个类别"
            )
        if part in PARTS:
            ids = set(version.split().ids(part))
            samples = [s for s in version.samples() if s.id in ids]
            if not samples:
                problems.append(
                    f"数据集版本 {version.dataset}@{version.version} 的 {part} 一张图都没有"
                )
    if problems:
        raise GateError(problems)
    images = (version.path / version.info["export"]["data_yaml"]).parent / part / "images"
    overlap = _overlap(trained_on, samples, images, cache) if other else None
    return EvalTarget(entry, version, part, samples, images, other, overlap)


def _resolve(text: str, problems: list[str]) -> DatasetVersion | None:
    """“名称@版本编号”或“名称”（最新版本）→ 数据集版本；找不到时记一条问题。"""
    name, _, ref = text.partition("@")
    try:
        if ref:
            return find_version(name, ref)
        versions = list_versions(name)
        if versions:
            return versions[0]
        return find_version(name, "")
    except VersionNotFoundError as exc:
        problems.append(f"{exc.message}。提示：{exc.hint}")
        return None


def _overlap(trained_on: str, samples: list[Sample], images: Path, cache: HashCache | None) -> int:
    """要评估的图片里，有几张和训练时的训练集内容完全相同。"""
    name, _, ref = trained_on.partition("@")
    trained = load_version(name, ref)
    folder = (trained.path / trained.info["export"]["data_yaml"]).parent / "train" / "images"
    digest = cache.hash if cache is not None else hash_file
    seen = {
        digest(folder / sid) for sid in trained.split().ids("train") if (folder / sid).is_file()
    }
    return sum(digest(images / s.id) in seen for s in samples)

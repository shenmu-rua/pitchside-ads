"""模型目录（ADR 0023）：列出、查找模型，设别名，核对权重。

只读模型说明 model.json，不碰几十兆的权重：几十个模型瞬间列完，还能按指标排序、按数据集筛选。
查看某一个模型时，重新计算权重的 md5，和说明里记的比较：权重文件被人悄悄替换了，立刻就能发现。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import check_name
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.models.card import MODEL_JSON, ModelCard, read_card, write_card

EXPORTS_DIR = "exports"  # 导出结果放在训练运行目录的 exports/ 下，和模型的来历待在一起（D7）


class ModelNotFoundError(PitchsideError):
    """找不到指定的模型。"""


class ExportNotFoundError(PitchsideError):
    """模型还没有导出成指定的格式。"""


@dataclass(frozen=True)
class ModelEntry:
    """目录里的一个模型：说明和它所在的运行目录。"""

    card: ModelCard
    dir: Path

    @property
    def weights(self) -> Path:
        """最好的那一轮的权重文件。"""
        return self.dir / self.card.weights["best"]


def list_models(*, dataset: str | None = None, sort: str | None = None) -> list[ModelEntry]:
    """全部模型（只读模型说明）。

    Args:
        dataset: 只列出这个数据集的模型；写成“名称”或“名称@版本编号”。
        sort: 按这个指标从高到低排；不写时新的在前。没有这个指标的模型排在最后。
    """
    entries = [
        ModelEntry(read_card(p.parent), p.parent)
        for p in sorted(runs_dir().glob(f"*/train/*/{MODEL_JSON}"))
    ]
    if dataset:
        entries = [
            e
            for e in entries
            if e.card.dataset == dataset or e.card.dataset.startswith(f"{dataset}@")
        ]
    if sort:
        return sorted(
            entries,
            key=lambda e: (sort in e.card.metrics, e.card.metrics.get(sort, 0.0)),
            reverse=True,
        )
    return sorted(entries, key=lambda e: e.card.ref.split("/")[-1], reverse=True)


def find_model(name: str) -> ModelEntry:
    """按引用、别名、显示名或运行编号的前几位找到模型。

    Raises:
        ModelNotFoundError: 找不到，或者前几位匹配到不止一个。
    """
    entries = list_models()
    exact = [
        e for e in entries if name in (e.card.ref, e.card.display_name) or name in e.card.aliases
    ]
    if len(exact) == 1:
        return exact[0]
    # 不止一个完全匹配（比如两个模型显示名相同）时按“匹配到不止一个”报错；没有完全匹配时再按运行编号的前几位找
    prefix = exact or [e for e in entries if e.card.ref.split("/")[-1].startswith(name)]
    if len(prefix) == 1:
        return prefix[0]
    if len(prefix) > 1:
        raise ModelNotFoundError(
            f"“{name}”匹配到 {len(prefix)} 个模型", hint="写完整的引用，或者用别名"
        )
    some = "、".join(e.card.display_name for e in entries[:5])
    raise ModelNotFoundError(
        f"没有名为“{name}”的模型", hint=f"已有的模型：{some}" if entries else "还没有训练过任何模型"
    )


def set_alias(name: str, alias: str) -> str | None:
    """给模型起一个别名。别名只是指向引用的指针：同一个别名只能指向一个模型，原来指向的模型会被摘掉它。

    Returns:
        原来拥有这个别名的模型的引用；没有时为 None。

    Raises:
        InvalidNameError: 别名不合法。
        ModelNotFoundError: 找不到模型。
    """
    check_name(alias, "别名")
    target = find_model(name)
    previous = None
    for entry in list_models():
        if alias in entry.card.aliases and entry.card.ref != target.card.ref:
            entry.card.aliases.remove(alias)
            write_card(entry.dir, entry.card)
            previous = entry.card.ref
    if alias not in target.card.aliases:
        target.card.aliases.append(alias)
        write_card(target.dir, target.card)
    return previous


def verify_weights(entry: ModelEntry) -> list[str]:
    """核对权重文件：存在，并且 md5 和模型说明里记的一致。返回发现的问题。"""
    if not entry.weights.is_file():
        return [f"权重文件不存在：{entry.card.weights['best']}"]
    actual = hash_file(entry.weights, "md5")
    if actual != entry.card.weights["md5"]:
        return [
            f"权重文件的 md5 是 {actual}，模型说明里记的是 {entry.card.weights['md5']}：权重被替换过"
        ]
    return []


def set_thresholds(name: str, thresholds: dict[str, float], source: str) -> ModelEntry:
    """把每个类别的推理阈值写进模型说明，并记下它们来自哪一次评估。

    Raises:
        ModelNotFoundError: 找不到模型。
        ValueError: 类别不在模型的类别表里，或者阈值不在 0～1 之间。
    """
    entry = find_model(name)
    for cls, value in thresholds.items():
        if cls not in entry.card.classes or not 0 <= value <= 1:
            raise ValueError(f"阈值不合法：{cls}={value}")
    entry.card.thresholds = dict(thresholds)
    entry.card.thresholds_from = source
    write_card(entry.dir, entry.card)
    return entry


def add_export(entry: ModelEntry, record: dict) -> ModelEntry:
    """把一条导出记录写进模型说明。同一个文件重新导出时，替换原来的记录。"""
    entry.card.exports = [r for r in entry.card.exports if r["file"] != record["file"]] + [record]
    write_card(entry.dir, entry.card)
    return entry


def find_export(entry: ModelEntry, fmt: str, file: str | None = None) -> dict:
    """模型的某种格式的导出记录：指定了文件就找那个文件，否则取最近导出的那个。

    Raises:
        ExportNotFoundError: 还没有导出过这种格式（或者没有这个文件）。
    """
    found = [
        r for r in entry.card.exports if r["format"] == fmt and (file is None or r["file"] == file)
    ]
    if not found:
        raise ExportNotFoundError(
            f"模型 {entry.card.ref} 还没有导出成 {fmt}" + (f"（{file}）" if file else ""),
            hint=f"先执行 pitchside model export {entry.card.display_name} --format {fmt}",
        )
    return found[-1]


def verify_export_file(entry: ModelEntry, record: dict) -> list[str]:
    """核对导出文件：存在，并且 md5 和导出记录里的一致。"""
    path = entry.dir / record["file"]
    if not path.is_file():
        return [f"导出文件不存在：{record['file']}"]
    actual = hash_file(path, "md5")
    if actual != record["md5"]:
        return [
            f"导出文件 {record['file']} 的 md5 是 {actual}，导出记录里是 {record['md5']}：文件被替换过"
        ]
    return []

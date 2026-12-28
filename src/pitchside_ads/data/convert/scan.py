"""自动扫描：在原始数据目录里找出图片和标注，算出样本身份，不要求用户按固定的结构摆放。

网上的数据集摆法很多：train/images/a.jpg、images/train/a.jpg、JPEGImages/a.jpg、train/a.jpg……规则只有一条：
**把路径里只说明“这是图片”“这是标注”的目录名去掉，剩下的就是样本身份**；标注用同样的规则去配对：

    train/images/a.jpg  →  train/a.jpg        train/labels/a.txt   →  train/a
    images/train/a.jpg  →  train/a.jpg        labels/train/a.txt   →  train/a
    JPEGImages/a.jpg    →  a.jpg              Annotations/a.xml    →  a

身份只取决于文件自己的路径，与目录里还有什么无关：以后新增数据，老样本的身份不变，划分也就不变。
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import IMAGE_SUFFIXES
from pitchside_ads.data.core.model import Sample, SourceData

logger = logging.getLogger(__name__)

# 只说明“放的是什么”的目录名（不区分大小写），不算进样本身份
IMAGE_DIRS = frozenset(["images", "image", "imgs", "img", "jpegimages"])
LABEL_DIRS = frozenset(["labels", "label", "annotations", "annotation", "anns", "xmls", "xml"])
ROLES = IMAGE_DIRS | LABEL_DIRS
# 整个跳过的目录：macOS 压缩包的附属文件、VOC 自带的分割掩码（也是图片，但不是样本）
SKIPPED = frozenset(["__macosx", "segmentationclass", "segmentationobject"])
# 是图片，但平台还不读：不能一声不响地漏掉
UNSUPPORTED = frozenset([".tif", ".tiff", ".gif", ".heic", ".heif", ".avif", ".jfif"])


@dataclass(frozen=True)
class Scan:
    """一次扫描的结果。

    Attributes:
        src: 扫描的目录。
        images: 样本身份 → 图片的实际位置，按身份排序。
        others: 图片以外的文件，读取器从里面挑自己认识的标注。
    """

    src: Path
    images: dict[str, Path]
    others: list[Path]

    def where(self, path: Path) -> str:
        """相对扫描目录的位置，用在提示里。"""
        return path.relative_to(self.src).as_posix()

    def read_text(self, path: Path) -> str:
        """读出一个标注文件的文字。带 BOM 的 UTF-8 也能读；别的编码（例如 GBK）报错，不猜。"""
        try:
            return path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise AnnotationError(
                f"{self.where(path)} 不是 UTF-8 编码", hint="用文本编辑器打开，另存为 UTF-8"
            ) from None

    def read_json(self, path: Path) -> Any:
        """读出一个 JSON 标注文件的内容。"""
        try:
            return json.loads(self.read_text(path))
        except json.JSONDecodeError as exc:
            raise AnnotationError(
                f"{self.where(path)} 第 {exc.lineno} 行：JSON 格式错误（{exc.msg}）",
                hint="重新导出这个文件，或者用文本编辑器打开检查",
            ) from None


def scan(src: Path) -> Scan:
    """扫描一个目录（含子目录），找出全部图片并算出样本身份。

    Raises:
        AnnotationError: 一张图片都没有；两张图片算出了同一个身份；或者不同文件夹里的两张图片会配到同一份标注。
    """
    images: dict[str, Path] = {}
    folders_of: dict[str, Path] = {}  # 去掉扩展名的身份 → 所在文件夹
    others: list[Path] = []
    # 按正斜杠的写法排序：Windows 上路径比较不分大小写，直接排序的结果和别的系统不一样
    for path in sorted((p for p in src.rglob("*") if p.is_file()), key=Path.as_posix):
        rel = path.relative_to(src)
        if any(p.startswith(".") or p.lower() in SKIPPED for p in rel.parts):
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            others.append(path)
            continue
        sample_id = identity(rel)
        if sample_id in images:
            raise AnnotationError(
                f"两张图片的样本身份都是 {sample_id}："
                f"{images[sample_id].relative_to(src).as_posix()}、{rel.as_posix()}",
                hint="它们可能是两份数据：分别放进不同名字的文件夹",
            )
        # 例如 images/a.jpg 和 labels/a.png：后者多半是分割掩码，放过它就会变成一张“已标注”的图
        if folders_of.setdefault(_key(sample_id), path.parent) != path.parent:
            raise AnnotationError(
                f"{rel.as_posix()} 和 {folders_of[_key(sample_id)].relative_to(src).as_posix()}/ "
                "里的同名图片会配到同一份标注",
                hint="如果它是掩码或预览图，移到 data/raw/ 以外；如果是另一份数据，放进不同名字的文件夹",
            )
        images[sample_id] = path
    if not images:
        raise AnnotationError(
            f"{src} 下没有找到图片（{'、'.join(IMAGE_SUFFIXES)}）", hint="如果是压缩包，请先解压"
        )
    folders = Counter(p.parent.relative_to(src).as_posix() for p in images.values())
    shown = "，".join(f"{name}/ {n} 张" for name, n in sorted(folders.items())[:6])
    logger.info("扫描到 %d 张图片：%s%s", len(images), shown, " ……" if len(folders) > 6 else "")
    skipped = Counter(p.suffix.lower() for p in others if p.suffix.lower() in UNSUPPORTED)
    if skipped:
        listing = "、".join(f"{n} 个 {suffix}" for suffix, n in sorted(skipped.items()))
        logger.warning("有暂不支持的图片格式，没有读取：%s（先转成 jpg 或 png）", listing)
    return Scan(src, dict(sorted(images.items())), others)


def identity(rel: Path) -> str:
    """相对路径去掉说明用途的目录名，就是样本身份。"""
    folders = [p for p in rel.parts[:-1] if p.lower() not in ROLES]
    return "/".join([*folders, rel.name])


def pair(found: Scan, labels: list[Path]) -> tuple[dict[str, Path], list[Path]]:
    """给每张图片找标注文件，返回（样本身份 → 标注文件，没有对上图片的标注文件）。

    先用同样的规则配：标注去掉说明用途的目录名，和图片的身份对得上就是一对。对不上的再看文件名：
    这个名字在全部图片、全部标注里都只出现一次，才按名字配对；否则不猜，留给调用者提醒。

    Raises:
        AnnotationError: 有两份标注对应同一张图片，不知道该用哪一份。
    """
    keys = {_key(i) for i in found.images}
    by_key: dict[str, Path] = {}
    rest = []
    for path in labels:
        key = _key(identity(path.relative_to(found.src)))
        if key not in keys:
            rest.append(path)
        elif key in by_key:
            raise AnnotationError(
                f"图片 {key} 有两份标注：{found.where(by_key[key])}、{found.where(path)}",
                hint="只能用一份：把不用的那一份移到别处",
            )
        else:
            by_key[key] = path
    matched = {i: by_key[_key(i)] for i in found.images if _key(i) in by_key}

    by_stem = {PurePosixPath(i).stem: i for i in found.images}
    image_names = Counter(PurePosixPath(i).stem for i in found.images)
    label_names = Counter(p.stem for p in labels)
    orphans = []
    for path in rest:
        if image_names[path.stem] == label_names[path.stem] == 1:
            matched[by_stem[path.stem]] = path
        else:
            orphans.append(path)
    return matched, orphans


def _key(sample_id: str) -> str:
    """去掉扩展名，图片和标注才能对上。"""
    return PurePosixPath(sample_id).with_suffix("").as_posix()


def source_data(found: Scan, samples: list[Sample]) -> SourceData:
    """组装读取结果。图片都在“某个目录 / 样本身份”的位置时，直接用那个目录；否则附上每张图的实际位置。"""
    sample_id, path = next(iter(found.images.items()))
    root = Path(*path.parts[: -len(PurePosixPath(sample_id).parts)])
    if all(root / i == p for i, p in found.images.items()):
        return SourceData(images=root, samples=samples)
    return SourceData(images=found.src, samples=samples, files=found.images)


def check_format(found: Scan, fmt: str, labels: dict[str, Path], orphans: list[Path]) -> None:
    """一张图片都没配上标注时，看看目录里是不是其实有标注：有就报错，不能当成“全部未标注”悄悄通过。

    Raises:
        AnnotationError: 标注和图片全都对不上，或者目录里是另一种格式的标注。
    """
    if labels:
        return
    clues = Counter(p.suffix.lower() for p in orphans)
    for suffix in (".xml", ".txt"):  # 这两种是一张图一个文件：能和图片配上的才算标注
        files = [p for p in found.others if p.suffix.lower() == suffix]
        clues[suffix] = max(clues[suffix], len(pair(found, files)[0]))
    clues[".json"] = sum(p.suffix.lower() == ".json" for p in found.others)
    listing = "、".join(f"{n} 个 {suffix}" for suffix, n in sorted(clues.items()) if n)
    if listing:
        raise AnnotationError(
            f"有 {len(found.images)} 张图片，但没有一张对得上 {fmt} 的标注；目录里有 {listing}",
            hint="检查 source.format 是不是写错了，或者标注和图片是不是同一份数据；"
            "如果真的一张都没标，把这些文件移到别处",
        )

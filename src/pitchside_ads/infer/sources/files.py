"""图片与文件夹帧源：只依赖 Pillow（ADR 0029）。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from PIL import Image, ImageOps

from pitchside_ads.infer.frames import FRAME_SOURCES, Frame, FrameSourceError, resolve

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def load_image(path: Path) -> Image.Image:
    """读一张图：按 EXIF 转成显示方向，转成 RGB。"""
    with Image.open(path) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


@FRAME_SOURCES.register("image", description="一张图片")
def image_source(*, path: str) -> Iterator[Frame]:
    """一张图片：只产出一帧。

    Raises:
        FrameSourceError: 文件不存在。
    """
    file = resolve(path)
    if not file.is_file():
        raise FrameSourceError(
            f"找不到图片 {path}", hint="路径可以是绝对路径，或者相对工作区的根目录"
        )
    yield Frame(load_image(file), 0, 0.0, path, file)


@FRAME_SOURCES.register("folder", description="一个文件夹里的全部图片（含子文件夹），按路径排序")
def folder_source(*, path: str, limit: int = 0) -> Iterator[Frame]:
    """文件夹里的图片，按相对路径排序，逐张产出。

    Args:
        path: 文件夹。
        limit: 最多读几张；0 表示全部。

    Raises:
        FrameSourceError: 文件夹不存在，或者里面一张图片都没有。
    """
    folder = resolve(path)
    if not folder.is_dir():
        raise FrameSourceError(
            f"找不到文件夹 {path}", hint="路径可以是绝对路径，或者相对工作区的根目录"
        )
    files = sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise FrameSourceError(
            f"文件夹 {path} 里没有图片", hint=f"支持的格式：{'、'.join(IMAGE_SUFFIXES)}"
        )
    for index, file in enumerate(files[:limit] if limit else files):
        yield Frame(load_image(file), index, 0.0, file.relative_to(folder).as_posix(), file)

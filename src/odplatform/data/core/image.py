"""图片信息：尺寸与 EXIF 方向（ADR 0013）。

手机竖着拍的照片，像素往往是横着存的，文件的 EXIF 信息里写着“显示时旋转 90 度”。统一表示一律用
显示方向：宽高按 EXIF 校正，框也在显示方向上。这里只读文件头（尺寸和 EXIF），不解码像素，所以很快。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image

from odplatform.data.core.errors import AnnotationError, ImageReadError
from odplatform.data.core.model import Box, Obj

ORIENTATION_TAG = 0x0112  # EXIF 里“方向”的编号
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")  # 认作图片的扩展名（不区分大小写）
SWAPPED = frozenset({5, 6, 7, 8})  # 这四种方向显示时要转 90°，宽和高互换


@dataclass(frozen=True)
class ImageInfo:
    """一张图片的尺寸与方向。

    Attributes:
        width: 显示方向的宽。
        height: 显示方向的高。
        raw_width: 文件里像素实际存放方向的宽。
        raw_height: 文件里像素实际存放方向的高。
        orientation: EXIF 方向，1～8；没有或无效时为 1（不需要旋转）。
    """

    width: int
    height: int
    raw_width: int
    raw_height: int
    orientation: int


def read_image_info(path: Path) -> ImageInfo:
    """读出图片的尺寸与 EXIF 方向。只读文件头，不解码像素。

    Raises:
        ImageReadError: 文件打不开，或者不是图片。
    """
    try:
        with Image.open(path) as image:  # Image.open 是惰性的：此时只读了文件头
            raw_width, raw_height = image.size
            orientation = int(image.getexif().get(ORIENTATION_TAG, 1) or 1)
    except OSError as exc:  # 打不开、不认识的格式都是 OSError（UnidentifiedImageError 是它的子类）
        raise ImageReadError(
            f"图片 {path} 打不开：{exc}", hint="文件可能已经损坏，或者根本不是图片"
        ) from None
    if not 1 <= orientation <= 8:  # 写坏了的方向值按“不旋转”处理
        orientation = 1
    if orientation in SWAPPED:
        return ImageInfo(raw_height, raw_width, raw_width, raw_height, orientation)
    return ImageInfo(raw_width, raw_height, raw_width, raw_height, orientation)


def orient_point(
    x: float, y: float, orientation: int, raw_width: int, raw_height: int
) -> tuple[float, float]:
    """把文件像素方向上的一个点，变换到显示方向上。W、H 是文件里像素方向的宽高。"""
    w, h = raw_width, raw_height
    return {
        1: (x, y),  # 不旋转
        2: (w - x, y),  # 左右镜像
        3: (w - x, h - y),  # 旋转 180°
        4: (x, h - y),  # 上下镜像
        5: (y, x),  # 沿主对角线翻转
        6: (h - y, x),  # 顺时针旋转 90° 才能正常显示
        7: (h - y, w - x),  # 沿副对角线翻转
        8: (y, w - x),  # 逆时针旋转 90° 才能正常显示
    }[orientation]


def orient_box(box: Box, orientation: int, raw_width: int, raw_height: int) -> Box:
    """把文件像素方向上的框，变换到显示方向上。

    框的两个角点各变换一次，再取最小、最大值，得到新的左上和右下。

    Args:
        box: 文件像素方向上的框。
        orientation: EXIF 方向，1～8。
        raw_width: 文件像素方向的宽 W。
        raw_height: 文件像素方向的高 H。
    """
    ax, ay = orient_point(box.x1, box.y1, orientation, raw_width, raw_height)
    bx, by = orient_point(box.x2, box.y2, orientation, raw_width, raw_height)
    return Box(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))


def orient_polygon(
    polygon: tuple[float, ...], orientation: int, raw_width: int, raw_height: int
) -> tuple[float, ...]:
    """把文件像素方向上的轮廓，逐点变换到显示方向上。"""
    points = zip(polygon[::2], polygon[1::2], strict=True)
    return tuple(
        v for x, y in points for v in orient_point(x, y, orientation, raw_width, raw_height)
    )


def align_to_display(
    objects: tuple[Obj, ...], declared: tuple[int, int] | None, info: ImageInfo, where: str
) -> tuple[Obj, ...]:
    """按标注里声明的图片尺寸，把框统一到显示方向。

    标注工具对 EXIF 的处理并不一致：有的按显示方向标，有的按文件像素方向标。看标注里声明的尺寸就知道：

    - 没有声明，或者等于显示方向的尺寸：框已经在显示方向上，原样返回；
    - 等于文件像素方向的尺寸（而 EXIF 要求旋转）：按 EXIF 方向把框变换过来；
    - 两个都不等：说明标注和图片对不上，报错。

    Args:
        objects: 标注里的目标，坐标在标注工具的方向上。
        declared: 标注里声明的 (宽, 高)；格式里没有这项信息时传 None。
        info: 图片的实际尺寸与方向。
        where: 出错时告诉用户是哪个文件。

    Raises:
        AnnotationError: 声明的尺寸与图片的两种方向都对不上。
    """
    if declared is None or declared == (info.width, info.height):
        return objects
    # orientation 为 1 时两种尺寸相同，前面已经返回
    if declared == (info.raw_width, info.raw_height):
        how = (info.orientation, info.raw_width, info.raw_height)
        return tuple(
            replace(  # 只换坐标，其余字段原样保留：以后给 Obj 加字段，这里不会把它弄丢
                o,
                box=orient_box(o.box, *how),
                polygons=tuple(orient_polygon(p, *how) for p in o.polygons),
                # 没有标注的点（v = 0）坐标没有意义，转了也没关系：Obj 会把它写回 0
                keypoints=tuple((*orient_point(x, y, *how), v) for x, y, v in o.keypoints),
            )
            for o in objects
        )
    raise AnnotationError(
        f"{where}：标注里的图片尺寸 {declared[0]}×{declared[1]} 与图片实际尺寸 {info.width}×{info.height} 对不上",
        hint="检查标注是否对应这张图片，或者图片是否被替换、缩放过",
    )

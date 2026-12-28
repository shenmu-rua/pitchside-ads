"""上传图片的检查与存放（FR-W13、D9-web 第 10 节的安全要求）。

- 先检查再存：大小不超过 10 MB；Pillow 认得出、是 JPEG 或 PNG；像素数不超过上限（防止 10 MB 的 PNG 解压成几个 GB）；
  完整解码一遍，截断、损坏的图在这里就发现；
- 存在 var/api/images/<日期>/ 下，文件名由程序生成（记录编号），不用上传时的名字：没有路径穿越，也不会重名；
- 数据库里只存相对 var/api/ 的路径；取图时再核对一遍，算出来的路径必须还在 var/api/ 里面。
"""

from __future__ import annotations

import io
import re
import secrets
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image, UnidentifiedImageError

from pitchside_ads.common.fileio import atomic_write_bytes
from pitchside_api.config import IMAGE_FORMATS, MAX_IMAGE_BYTES, MAX_PIXELS, MB
from pitchside_api.db import api_dir
from pitchside_api.errors import ApiError

IMAGES_DIR = "images"
ONLY_IMAGES = "只接受 jpg、png 图片"
_SIGNATURES = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")  # JPEG、PNG 的文件头
_OTHER_IMAGES = (b"GIF8", b"RIFF", b"BM")  # GIF、WebP、BMP：是图片，放过去由下面说明“不支持”
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class CheckedImage:
    """检查过的图片：原样的字节和该用的扩展名。"""

    data: bytes
    suffix: str


def check_image(data: bytes) -> CheckedImage:
    """检查一张上传的图片。

    Raises:
        ApiError: 太大（413）；空的、不是图片、格式不对、损坏（415）。
    """
    if len(data) > MAX_IMAGE_BYTES:
        raise ApiError(
            413,
            f"图片超过 {MAX_IMAGE_BYTES // MB} MB 的上限",
            hint="压缩或缩小后再上传",
        )
    if not data:
        raise ApiError(415, "文件是空的", hint=ONLY_IMAGES)
    if not data.startswith(_SIGNATURES + _OTHER_IMAGES):  # 先看文件头：不像图片的东西不交给解码库
        raise ApiError(415, "打不开这张图片：文件损坏，或者不是图片", hint=ONLY_IMAGES)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in IMAGE_FORMATS:
                raise ApiError(415, f"不支持 {image.format} 格式", hint=ONLY_IMAGES)
            if image.width * image.height > MAX_PIXELS:
                raise ApiError(
                    413,
                    f"图片有 {image.width}×{image.height} 像素，超过 {MAX_PIXELS // 1_000_000} 百万像素的上限",
                    hint="缩小后再上传",
                )
            image.load()  # 完整解码一遍：截断、损坏的图在这里发现
            return CheckedImage(data, IMAGE_FORMATS[image.format])
    except ApiError:
        raise
    except (
        ImportError,  # 装了 ultralytics 时，它改写过的 Image.open 遇到认不出的图会去导入 pi_heif
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise ApiError(415, "打不开这张图片：文件损坏，或者不是图片", hint=ONLY_IMAGES) from exc


def display_name(filename: str | None, *, keep_dirs: bool = False) -> str:
    """上传时的文件名，去掉控制字符：只用于显示，从不用来拼路径。

    Args:
        keep_dirs: 保留目录（zip 里的 site01/cam1_0001.jpg 比 cam1_0001.jpg 好认），但去掉 .. 和开头的 /。
    """
    raw = _CONTROL.sub("", (filename or "").replace("\\", "/"))
    parts = [p for p in PurePosixPath(raw).parts if p not in ("/", ".", "..")]
    name = "/".join(parts) if keep_dirs else (parts[-1] if parts else "")
    name = PureWindowsPath(name).name if not keep_dirs else name  # 去掉 C: 这样的盘符
    return name.strip()[-200:] or "未命名"


def new_id() -> str:
    """记录、批量任务的编号：16 位十六进制随机数。"""
    return secrets.token_hex(8)


def save_original(record_id: str, day: str, image: CheckedImage) -> str:
    """把原图原样存好，返回相对 var/api/ 的路径。"""
    rel = f"{IMAGES_DIR}/{day}/{record_id}{image.suffix}"
    atomic_write_bytes(api_dir() / rel, image.data)
    return rel


def save_rendered(record_id: str, day: str, rendered: Image.Image) -> str:
    """把核心库画好的图存成 JPEG，返回相对 var/api/ 的路径。"""
    buffer = io.BytesIO()
    rendered.save(buffer, format="JPEG", quality=90)
    rel = f"{IMAGES_DIR}/{day}/{record_id}.rendered.jpg"
    atomic_write_bytes(api_dir() / rel, buffer.getvalue())
    return rel


def resolve(rel: str) -> Path:
    """数据库里的相对路径 → 文件。算出来的路径必须在 var/api/ 里面，文件必须存在。

    Raises:
        ApiError: 不在 var/api/ 里面，或者文件不在了（404）。
    """
    base = api_dir().resolve()
    path = (base / rel).resolve()
    if base not in path.parents or not path.is_file():
        raise ApiError(
            404, "图片文件不在了", hint="可能被人手动删除；var/api/images/ 下的文件不要手动改动"
        )
    return path

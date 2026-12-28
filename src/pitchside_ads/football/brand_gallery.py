"""只读、独立来源的足球广告品牌参考图库。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError

if TYPE_CHECKING:
    from PIL import Image

SHA = re.compile(r"[0-9a-f]{64}")
IDENTIFIER = re.compile(r"[^\W_][\w.-]*")
SPLIT = re.compile(
    r"(?:^|[\W_])(?:tests?|testing|train|training|val|valid|validation|holdout|eval|evaluation)"
    r"(?:$|[\W_0-9])|测试|训练|验证集|留出集",
    re.IGNORECASE,
)
BACKGROUND = (114, 114, 114)
FIELDS = {"brand_id", "image", "sha256", "source", "origin", "split"}


def _digest(value: object) -> str:
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ConfigError("图库摘要须为 64 位小写十六进制 SHA-256")
    return value


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ConfigError("品牌及来源编号须以字母或数字开头，只允许字母、数字、下划线、点和短横线")
    return value


def local_path(value: str) -> Path:
    """先做词法校验，网络路径、设备名和跨平台歧义路径不能交给文件系统。"""
    if not isinstance(value, str) or not value or value != value.strip() or not value.isprintable():
        raise ConfigError("品牌检索只接受非空的本地文件路径")
    path, win = Path(value), PureWindowsPath(value)
    if (
        value.startswith(("\\", "//"))
        or ":" in value[len(path.drive) :]
        or (win.drive and not path.is_absolute())
        or (os.name != "nt" and "\\" in value)
        or ".." in win.parts
        or any(p.endswith((".", " ")) or PureWindowsPath(p).is_reserved() for p in win.parts)
    ):
        raise ConfigError("品牌检索禁止网络、设备和目录回退路径")
    path = path.absolute()
    if os.name == "nt":
        import ctypes

        if path.drive.startswith("\\") or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4:
            raise ConfigError("品牌检索禁止网络驱动器")
    return path


def local_file(path: Path) -> Path:
    try:
        for component in (*reversed(path.parents), path):
            info = component.lstat()
            if (
                stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ConfigError("品牌检索禁止符号链接和目录联接")
        if not stat.S_ISREG(info.st_mode):
            raise ConfigError("品牌检索输入须为本地普通文件")
    except OSError as exc:
        raise ConfigError("品牌检索本地文件不可用") from exc
    return path


def _unique(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ConfigError("品牌图库 JSON 出现重复字段")
    return obj


@dataclass(frozen=True)
class Reference:
    brand_id: str
    image: Path
    sha256: str

    def read(self) -> Image.Image:
        """对同一份字节验摘要并解码。拒绝多帧图，透明区域统一填灰。"""
        from PIL import Image, ImageOps

        try:
            path = local_file(self.image)
            if path.stat().st_nlink > 1:
                raise ConfigError("参考图不能使用硬链接")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.sha256:
                raise ConfigError("品牌参考图 SHA-256 不符")
            with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "BMP", "TIFF")) as src:
                if getattr(src, "n_frames", 1) != 1:
                    raise ConfigError("品牌参考图必须为单帧")
                rgba = ImageOps.exif_transpose(src).convert("RGBA")
                alpha = rgba.getchannel("A")
                if not alpha.getbbox():
                    raise ConfigError("品牌参考图不能全透明")
                rgb = Image.new("RGB", rgba.size, BACKGROUND)
                rgb.paste(rgba, mask=alpha)
                return rgb
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ConfigError("品牌参考图无法读取或解码") from exc


def _reference(root: Path, item: dict) -> Reference:
    if not isinstance(item, dict) or item.keys() != FIELDS or item["split"] != "reference":
        raise ConfigError("参考项字段不全、存在未知字段或不属于独立 reference 划分")
    if item["source"] not in ("official", "licensed", "original"):
        raise ConfigError("参考图只允许官方、授权或自制的独立来源")
    origin, name = _identifier(item["origin"]), item["image"]
    if (
        not isinstance(name, str)
        or "\\" in name
        or ":" in name
        or any(p in ("", ".", "..") for p in name.split("/"))
        or SPLIT.search(unicodedata.normalize("NFKC", name))
        or SPLIT.search(unicodedata.normalize("NFKC", origin))
    ):
        raise ConfigError("参考图须提供独立来源编号和库内相对路径，禁止训练或评估素材")
    return Reference(
        _identifier(item["brand_id"]), local_path(str(root / name)), _digest(item["sha256"])
    )


def read_gallery(
    gallery: str, gallery_sha256: str, excluded_sha256: tuple[str, ...]
) -> tuple[str | None, list[Reference]]:
    """校验清单和来源，按品牌与摘要排序。图像字节在编码相应批次时读取。"""
    if not isinstance(excluded_sha256, (list, tuple)):
        raise ConfigError("禁用素材摘要须为序列")
    excluded = {_digest(value) for value in excluded_sha256}
    if gallery_sha256 != "":
        _digest(gallery_sha256)
    if gallery == "":
        if gallery_sha256:
            raise ConfigError("指定图库摘要时必须提供清单")
        return None, []
    path = local_path(gallery)
    if SPLIT.search(path.name) or any(SPLIT.fullmatch(p) for p in path.parent.parts):
        raise ConfigError("品牌图库不能位于训练或评估划分")
    try:
        raw = local_file(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if gallery_sha256 and digest != gallery_sha256:
            raise ConfigError("品牌图库清单 SHA-256 不符")
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ConfigError("品牌图库清单无法读取或解析") from exc
    if (
        not isinstance(obj, dict)
        or obj.keys() != {"schema", "references"}
        or obj["schema"] != "football-brand-gallery-v1"
        or not isinstance(obj["references"], list)
    ):
        raise ConfigError("需要 football-brand-gallery-v1 清单和 references 数组")
    references = [_reference(path.parent, item) for item in obj["references"]]
    brands = {ref.brand_id for ref in references}
    if len({unicodedata.normalize("NFKC", key).casefold() for key in brands}) != len(brands):
        raise ConfigError("品牌编号的大小写或字符宽度冲突，请为同品牌变体使用同一编号")
    digests = {ref.sha256 for ref in references}
    if excluded & digests:
        raise ConfigError("品牌图库包含禁用素材")
    if len(digests) != len(references):
        raise ConfigError("品牌图库包含重复参考图")
    return digest, sorted(references, key=lambda ref: (ref.brand_id, ref.sha256))

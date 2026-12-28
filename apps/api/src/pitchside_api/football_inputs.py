"""足球任务的受控文件和直播来源。原始文件名和直播地址均不进入任务记录。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.media import _check_file, stream_source
from pitchside_api.config import MAX_IMAGE_BYTES, MB
from pitchside_api.errors import ApiError
from pitchside_api.storage import check_image

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi")
IMAGE_EXT = (".jpg", ".jpeg", ".png")
_JOB = re.compile("[a-f0-9]{32}")


def local(path: Path) -> Path:
    """服务端路径必须在本机，拒绝所有层级的符号链接及 Windows 目录联接。"""
    path = Path(path)
    if str(path).startswith(("//", "\\\\")) or ".." in path.parts:
        raise ApiError(400, "仅可使用受控本机目录")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        if part.is_symlink() or part.is_junction():
            raise ApiError(409, "业务目录或文件不能经过链接")
    return path


def job_dir(root: Path, job_id: str) -> Path:
    if type(job_id) is not str or not _JOB.fullmatch(job_id):
        raise ApiError(404, "任务编号无效")
    return local(root / "jobs" / job_id)


def regular(path: Path) -> Path:
    path = local(path)
    if not path.is_file():
        raise ApiError(404, "没有对应的本机文件")
    if path.stat(follow_symlinks=False).st_nlink != 1:
        raise ApiError(409, "业务文件不允许硬链接")
    return path


def verified(path: Path, digest: str) -> Path:
    path = regular(path)
    if not isinstance(digest, str) or hash_file(path) != digest:
        raise ApiError(409, "本机文件摘要与登记记录不符")
    return path


def source_file(folder: Path, receipt: dict) -> Path:
    suffix = receipt.get("suffix")
    if suffix not in VIDEO_EXT + IMAGE_EXT:
        raise ApiError(404, "该来源没有本机原文件")
    path = verified(folder / ("source" + suffix), receipt.get("sha256"))
    if path.stat().st_size != receipt.get("bytes"):
        raise ApiError(409, "原文件大小与登记记录不符")
    return path


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError
    return values


def stream_presets(streams: dict[str, str] | None) -> dict:
    """在构造服务时一次性校验运维配置。只向服务返回不显示地址的来源对象。"""
    try:
        if streams is None:
            raw = os.getenv("PITCHSIDE_FOOTBALL_STREAMS") or "{}"
            if len(raw) > 128 * 1024:
                raise ValueError
            streams = json.loads(raw, object_pairs_hook=_unique)
        if type(streams) is not dict or len(streams) > 64:
            raise ValueError
        result = {}
        for alias, value in streams.items():
            if (
                not isinstance(alias, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", alias)
                or not isinstance(value, str)
                or len(value) > 2048
            ):
                raise ValueError
            result[alias] = stream_source(alias, streams)
        return result
    except (ValueError, PitchsideError, RecursionError):
        raise ApiError(503, "直播别名配置无效，请检查本机服务配置") from None


@dataclass(frozen=True, slots=True)
class Upload:
    path: Path
    kind: str
    size: int
    digest: str

    def receipt(self) -> dict:
        return {"suffix": self.path.suffix, "bytes": self.size, "sha256": self.digest}


def _extension(filename: str) -> str:
    if (
        type(filename) is not str
        or not 1 <= len(filename) <= 255
        or re.search(r'[/\\:*?"<>|\x00-\x1f\x7f]', filename)
    ):
        raise ApiError(400, "请仅提供不带路径的文件名")
    suffix = Path(filename).suffix.lower()
    if suffix not in IMAGE_EXT + VIDEO_EXT:
        raise ApiError(415, "仅支持 MP4、MOV、M4V、WebM、MKV、AVI 录像或 JPEG、PNG 单图")
    return suffix


def _copy(file: BinaryIO, path: Path, limit: int) -> tuple[int, str]:
    size, digest = 0, hashlib.sha256()
    with path.open("xb") as out:
        while True:
            requested = min(MB, limit + 1 - size)
            block = file.read(requested)
            if not isinstance(block, bytes):
                raise ApiError(400, "请上传二进制文件")
            if not block:
                break
            if len(block) > requested or size + len(block) > limit:
                raise ApiError(413, "上传文件超过本机容量上限")
            size += len(block)
            out.write(block)
            digest.update(block)
        if not size:
            raise ApiError(415, "上传文件不能为空")
        out.flush()
        os.fsync(out.fileno())
    return size, digest.hexdigest()


def _inspect(path: Path, suffix: str, image: bool) -> None:
    if image:
        with path.open("rb") as src:
            checked = check_image(src.read(MAX_IMAGE_BYTES + 1))
        if checked.suffix != (".jpg" if suffix == ".jpeg" else suffix):
            raise ApiError(415, "图片内容和扩展名不符")
        return
    try:
        _check_file(path)
    except PitchsideError:
        raise ApiError(415, "无法识别本地独立影片，拒绝播放列表和外部媒体引用") from None


@contextmanager
def upload(root: Path, file: BinaryIO, filename: str, limit: int) -> Iterator[Upload]:
    """读至上限再多一个字节。任务登记成功后由调用方将文件改名到新任务目录。"""
    suffix = _extension(filename)
    image = suffix in IMAGE_EXT
    limit = min(limit, MAX_IMAGE_BYTES) if image else limit
    with TemporaryDirectory(dir=local(root), prefix=".upload-") as temp:
        path = Path(temp) / "source.part"
        try:
            size, digest = _copy(file, path, limit)
            _inspect(path, suffix, image)
            final = path.with_suffix(suffix)
            path.rename(final)
        except ApiError:
            raise
        except Exception:
            raise ApiError(400, "读取或保存上传文件失败，请检查文件和本机剩余空间") from None
        yield Upload(final, "image" if image else "file", size, digest)

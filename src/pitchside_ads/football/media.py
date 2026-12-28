"""视频来源边界、受控解码与单遍采样契约。可选依赖在运行时导入。"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Generator, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, BinaryIO
from urllib.parse import urlsplit

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.naming import NAME_RE
from pitchside_ads.infer.frames import FrameSourceError, stop_signal

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class MediaSample:
    image: Image.Image = field(repr=False)
    frame_index: int
    start_ms: int
    end_ms: int
    cut_id: int
    end_estimated: bool
    gap_before_ms: int
    source_ms: int | None


@dataclass(slots=True)
class MediaStats:
    kind: str
    time_base: str
    clock_estimated: bool
    sample_fps: float
    width: int = 0
    height: int = 0
    nominal_fps: float | None = None
    declared_frames: int | None = None
    declared_mismatch: bool | None = None
    decoded_frames: int = 0
    sampled_frames: int = 0
    coalesced_frames: int = 0
    dropped_tails: int = 0
    first_ms: int | None = None
    last_ms: int | None = None
    cuts: int = 0
    gaps: int = 0
    gap_ms: int = 0
    disconnects: int = 0
    retries: int = 0
    reconnects: int = 0
    duration_limited: bool = False
    stop_reason: str = "running"


@dataclass(slots=True)
class MediaReader:
    stats: MediaStats
    _samples: Iterator[MediaSample] = field(repr=False)

    def __iter__(self) -> MediaReader:
        return self

    def __next__(self) -> MediaSample:
        return next(self._samples)


class _Stream:
    """只在内存中保存运维映射中的地址。repr 与统计中均不包含来源字符串。"""

    __slots__ = ("_url",)

    def __init__(self, key: str, presets: Mapping[str, str]) -> None:
        if not isinstance(key, str) or not NAME_RE.fullmatch(key) or key not in presets:
            raise ConfigError("直播源未登记")
        url = presets[key]
        if not isinstance(url, str) or re.search(r"[\s\\@?#%;\x00-\x1f\x7f]", url):
            raise ConfigError("直播源只能使用无凭据、无查询、无片段的公开地址")
        try:
            parts = urlsplit(url)
            valid = parts.scheme in {"rtsp", "http", "https"} and parts.hostname and parts.port != 0
        except ValueError:
            valid = False
        if not valid:
            raise ConfigError("直播源的协议、主机或端口无效")
        self._url = url


def stream_source(key: str, presets: Mapping[str, str]) -> _Stream:
    """presets 仅由运维提供。任务只能选择已登记的键，不能提交地址。"""
    return _Stream(key, presets)


def _check_mp4(file: BinaryIO, length: int) -> None:
    """沿容器目录检查数据引用，跳过 mdat 数据体，支持片尾 moov 和 64 位长度。"""
    folders = {b"moov", b"trak", b"mdia", b"minf", b"dinf", b"meta"}
    stack = [(0, length, 0)]
    boxes = 0
    movie = False
    while stack:
        start, end, depth = stack.pop()
        while start < end:
            file.seek(start)
            head = file.read(8)
            size, kind = int.from_bytes(head[:4], "big"), head[4:]
            if size == 1:
                size = int.from_bytes(file.read(8), "big")
            elif size == 0:
                size = end - start
            start += size
            boxes += 1
            if len(head) != 8 or not file.tell() <= start <= end or boxes > 100000 or depth > 12:
                raise FrameSourceError("影片目录损坏或过于复杂")
            if kind in folders:
                movie |= kind == b"moov" and depth == 0
                stack.append((file.tell() + (4 if kind == b"meta" else 0), start, depth + 1))
            elif kind in {b"rmra", b"rdrf"}:
                raise FrameSourceError("不允许外部影片引用")
            elif kind == b"dref":
                header = file.read(8)
                count = int.from_bytes(header[4:], "big")
                if len(header) != 8 or count > 1024:
                    raise FrameSourceError("影片数据引用无效")
                for _ in range(count):
                    entry = file.read(12)
                    n = int.from_bytes(entry[:4], "big")
                    if (
                        len(entry) != 12
                        or n != 12
                        or entry[4:8] not in {b"url ", b"alis"}
                        or not entry[11] & 1
                    ):
                        raise FrameSourceError("不允许外部媒体引用")
                if file.tell() != start:
                    raise FrameSourceError("影片数据引用长度不一致")
    if not movie:
        raise FrameSourceError("找不到本地影片目录")


def _check_file(path: Path) -> None:
    if path.as_posix().startswith("//") or path.suffix.lower() in {
        ".m3u",
        ".m3u8",
        ".pls",
        ".mpd",
        ".url",
    }:
        raise FrameSourceError("只接受本地独立影片")
    try:
        if not path.is_file():
            raise FrameSourceError("找不到本地影片")
        with path.open("rb") as file:
            head = file.read(4096)
            if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
                return
            if head[:4] == b"\x1a\x45\xdf\xa3" and (b"webm" in head or b"matroska" in head):
                return
            if head[4:8] in {b"ftyp", b"moov", b"wide", b"free", b"mdat"}:
                _check_mp4(file, path.stat().st_size)
                return
    except OSError:
        raise FrameSourceError("无法读取本地影片") from None
    raise FrameSourceError("只接受独立的 MP4/MOV、WebM/MKV 或 AVI 影片，拒绝播放列表")


@contextmanager
def open_media(
    source: Path | _Stream, *, stop: Event | None = None, **options: Any
) -> Iterator[MediaReader]:
    """通过足球注册表构造采样器。即使中途退出，也会关闭解码器。"""
    from pitchside_ads.football.registry import STAGES

    if not isinstance(source, Path | _Stream):
        raise ConfigError("须提供本地 Path 或已登记的直播来源")
    name = "media-sampler"
    params = STAGES.check_params(name, options, where="football.media")
    sampler = STAGES.get(name)(**params)
    live = isinstance(source, _Stream)
    arrival = params["stream_clock"] == "arrival"
    if arrival and not live:
        raise ConfigError("本地录像必须使用源时间戳")
    stats = MediaStats(
        "stream" if live else "file",
        "arrival_monotonic" if arrival else "opencv_pos_msec",
        arrival,
        params["sample_fps"],
    )
    with closing(sampler(source, stats, stop or stop_signal())) as samples:
        try:
            yield MediaReader(stats, samples)
        finally:
            if stats.stop_reason == "running":
                stats.stop_reason = "closed"


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    bgr: np.ndarray
    index: int
    ms: int
    source_ms: int | None
    reconnected: bool


def _open(cv2: Any, source: Path | _Stream, timeout_ms: int) -> Any:
    if isinstance(source, Path):
        return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    for name in ("CAP_FFMPEG", "CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
        if not hasattr(cv2, name):
            raise FrameSourceError("直播后端不支持打开和读取超时")
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        timeout_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        timeout_ms,
    ]
    return cv2.VideoCapture(source._url, cv2.CAP_FFMPEG, params)


def _number(capture: Any, prop: int) -> float | None:
    try:
        value = float(capture.get(prop))
    except Exception:
        return None
    return value if math.isfinite(value) and value > 0 else None


def decode_media(
    source: Path | _Stream,
    stats: MediaStats,
    stop: Event,
    *,
    timeout_ms: int,
    retry_ms: int,
    max_retries: int,
) -> Generator[DecodedFrame]:
    """按成功解码顺序取帧，原生后端的异常可能含地址，不能转交调用方。"""
    import cv2

    live = isinstance(source, _Stream)
    if not live and not stop.is_set():
        _check_file(source)
    last_arrival = None
    first_arrival = None
    while not stop.is_set():
        capture = None
        received = False
        offset = 0
        try:
            try:
                capture = _open(cv2, source, timeout_ms)
                opened = capture.isOpened()
            except FrameSourceError:
                raise
            except Exception:
                opened = False
            if opened:
                stats.nominal_fps = _number(capture, cv2.CAP_PROP_FPS)
                if not live:
                    count = _number(capture, cv2.CAP_PROP_FRAME_COUNT)
                    stats.declared_frames = round(count) if count else None
            while opened and not stop.is_set():
                try:
                    ok, bgr = capture.read()
                except Exception:
                    if not live:
                        raise FrameSourceError("本地影片解码失败") from None
                    break
                if not ok or stop.is_set():
                    break
                now = time.monotonic_ns() // 1_000_000
                if first_arrival is None:
                    first_arrival = now
                reconnected = not received and last_arrival is not None
                index = stats.decoded_frames
                stats.decoded_frames += 1
                if (
                    getattr(bgr, "ndim", 0) != 3
                    or bgr.shape[2] != 3
                    or min(bgr.shape) < 1
                    or bgr.dtype != "uint8"
                ):
                    raise FrameSourceError("解码帧须为非空 8 位 BGR 图像")
                stats.height, stats.width = bgr.shape[:2]
                raw = None
                if stats.clock_estimated:
                    ms = now - first_arrival
                else:
                    try:
                        value = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                    except Exception:
                        value = math.nan
                    if not math.isfinite(value) or value < 0:
                        raise FrameSourceError("解码器未提供有效源时间戳")
                    raw = round(value)
                    if live and not received:
                        base = 0
                        if reconnected:
                            base = stats.last_ms + max(1, now - last_arrival)
                        offset = base - raw
                    ms = raw + offset
                if stats.last_ms is not None and ms <= stats.last_ms:
                    if stats.clock_estimated and ms == stats.last_ms:
                        stats.coalesced_frames += 1
                        continue
                    raise FrameSourceError("源时间戳重复或倒退，无法可靠计时")
                if stats.first_ms is None:
                    stats.first_ms = ms
                if reconnected:
                    stats.reconnects += 1
                stats.last_ms, last_arrival, received = ms, now, True
                yield DecodedFrame(bgr, index, ms, raw, reconnected)
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    raise FrameSourceError("无法关闭视频解码器") from None
        if stop.is_set():
            break
        if not live:
            if not received:
                raise FrameSourceError("本地影片打不开或没有可解码的视频帧")
            stats.stop_reason = "eof"
            if stats.declared_frames is not None:
                stats.declared_mismatch = stats.declared_frames != stats.decoded_frames
            return
        if received:
            stats.disconnects += 1
        if stats.retries >= max_retries:
            if stats.first_ms is None:
                raise FrameSourceError("预设直播源不可用，重试已耗尽")
            stats.stop_reason = "disconnected"
            return
        if stop.wait(retry_ms / 1000):
            break
        stats.retries += 1
    stats.stop_reason = "stopped"

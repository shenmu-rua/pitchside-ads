"""受控本机录像的单帧辅助解码，只消费已通过来源核验的本机文件。"""

from __future__ import annotations

import hashlib
import itertools
import math
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic

from pitchside_ads.football.media import _check_file

_MAX_STEPS = 80
_MAX_JPEG = 1024 * 1024
_MAX_PIXELS = 4096 * 2304
_TIMEOUT_MS = 3500
_NEAR = 12


class PlaybackError(Exception):
    """可显示的本机解码故障，原生异常与本机路径不带出调用边界。"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True, slots=True)
class PlaybackFrame:
    """只含受控的源信息、请求与观测位置。jpeg 为临时预览，无归档效力。"""

    jpeg: bytes = field(repr=False)
    requested_frame_index: int | None
    requested_time_ms: int | None
    frame_index: int | None
    source_ms: int | None
    index_exact: bool
    time_exact: bool
    method: str
    width: int
    height: int
    source_sha256: str
    jpeg_sha256: str
    limitations: tuple[str, ...]
    kind: str = "source_replay"
    archival: bool = False

    @property
    def exact(self) -> bool:
        return self.index_exact if self.requested_frame_index is not None else self.time_exact

    def metadata(self) -> dict:
        body = asdict(self)
        del body["jpeg"]
        return {**body, "exact": self.exact, "limitations": list(self.limitations)}


@dataclass(slots=True)
class PlaybackSource:
    """调用方核对录像摘要和帧清单后，传入按时间递增的源毫秒与原帧号映射。"""

    path: Path = field(repr=False)
    digest: str
    anchors: dict[int, int] = field(repr=False)
    indices: list[int] = field(init=False, repr=False)
    times: list[int] = field(init=False, repr=False)

    def __post_init__(self):
        _check_file(self.path)
        self.anchors = dict(self.anchors)
        self.indices = list(self.anchors.values())
        self.times = list(self.anchors)
        for values in (self.indices, self.times):
            if any(type(v) is not int or v < 0 for v in values) or any(
                a >= b for a, b in itertools.pairwise(values)
            ):
                raise PlaybackError("invalid_media", "任务帧清单中的定位点无效")

    def frame(self, index: int | None, ms: int | None, width: int) -> PlaybackFrame:
        """按解码后的源时间或帧号返回临时 JPEG。调用方负责前后核验源文件。"""
        validate_target(index, ms, width)
        try:
            return _render(self, index, ms, width)
        except PlaybackError:
            raise
        except Exception:
            raise PlaybackError("invalid_media", "本机录像解码失败，请核对录像和解码支持") from None

    def start(self, index: int | None, ms: int | None):
        """选择目标之前最近的可信采样点，只在有界距离内向前解码。"""
        by_index = index is not None
        requested = index if by_index else ms
        values = self.indices if by_index else self.times
        pos = bisect_right(values, requested) - 1
        if pos >= 0 and requested - values[pos] <= (32 if by_index else 750):
            return "frame", self.indices[pos]
        if by_index:
            return "frame", max(0, index - 2)
        return "time", max(0, ms - 100)


@dataclass(slots=True)
class _Decoded:
    image: object
    index: int | None
    ms: int | None
    method: str


def _timestamp(value):
    if math.isfinite(value) and 0 <= value < 2**53:
        return round(value)
    return None


def _reported_index(value):
    if math.isfinite(value) and 1 <= value <= 2**53 and value.is_integer():
        return int(value) - 1
    return None


def _open(cv2, path):
    params = []
    for prop, value in (
        ("CAP_PROP_OPEN_TIMEOUT_MSEC", _TIMEOUT_MS),
        ("CAP_PROP_READ_TIMEOUT_MSEC", _TIMEOUT_MS),
        ("CAP_PROP_N_THREADS", 1),
        ("CAP_PROP_HW_ACCELERATION", 0),
    ):
        if hasattr(cv2, prop):
            params.extend([getattr(cv2, prop), value])
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)


def _deadline(until):
    if monotonic() >= until:
        raise PlaybackError("unavailable", "本次定位超出解码时限，请改选邻近采样点")


def _position(cap, cv2, source, index, ms):
    field, position = source.start(index, ms)
    if (index is not None and index < _NEAR) or (ms is not None and ms < 180) or not position:
        return True
    prop = cv2.CAP_PROP_POS_FRAMES if field == "frame" else cv2.CAP_PROP_POS_MSEC
    if not cap.set(prop, position):
        raise PlaybackError("invalid_media", "该录像不支持所需的随机定位，请改用归档采样帧")
    return False


def _checked_size(width, height):
    if not (
        0 < width <= _MAX_PIXELS and 0 < height <= _MAX_PIXELS and width * height <= _MAX_PIXELS
    ):
        raise PlaybackError("limit", "原录像帧超过辅助回放的像素限制")


def _read(cv2, cap, source, index, ms, until):
    if not cap.isOpened():
        raise PlaybackError("invalid_media", "无法打开本机录像")
    _checked_size(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sequential = _position(cap, cv2, source, index, ms)
    method = "sequential" if sequential else "seek"
    previous = None
    for count in range(_MAX_STEPS):
        _deadline(until)
        ok, frame = cap.read()
        _deadline(until)
        if not ok:
            raise PlaybackError("out_of_range", "已到录像末尾，无法确认请求位置")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != "uint8":
            raise PlaybackError("invalid_media", "解码器返回的帧格式无效")
        _checked_size(frame.shape[1], frame.shape[0])
        current_ms = _timestamp(cap.get(cv2.CAP_PROP_POS_MSEC))
        reported = _reported_index(float(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        number = count if sequential else reported
        if previous is not None:
            if current_ms is not None and previous.ms is not None and current_ms <= previous.ms:
                raise PlaybackError("invalid_media", "解码时间戳重复或倒退，无法确认位置")
            if not sequential and previous.index is not None and reported != previous.index + 1:
                raise PlaybackError("invalid_media", "解码帧号未连续递增，请改用归档采样帧")
        if current_ms is not None and current_ms in source.anchors:
            expected = source.anchors[current_ms]
            if number is not None and number != expected:
                raise PlaybackError("invalid_media", "源时间戳与任务登记的帧号不一致，无法可靠定位")
            number = expected
            if not sequential:
                method = "sample_anchor"
        if method == "sample_anchor" and current_ms is None:
            method = "seek"
        current = _Decoded(frame, number, current_ms, method)
        if index is not None:
            if number is None:
                raise PlaybackError("invalid_media", "解码器没有提供可核对的帧号")
            if number == index:
                return current
            if number > index:
                raise PlaybackError("out_of_range", "随机定位已越过请求帧，请使用邻近采样点")
        else:
            if current_ms is None:
                raise PlaybackError("invalid_media", "解码器没有提供可核对的源时间戳")
            if current_ms == ms:
                return current
            if current_ms > ms:
                if previous is not None:
                    return previous
                raise PlaybackError("out_of_range", "无法在请求时间前找到可靠画面")
        previous = current
    raise PlaybackError("out_of_range", "超出单次逐帧定位上限，请改选邻近采样点")


def _jpeg(cv2, frame, width, until):
    h, w = frame.shape[:2]
    scale = min(1, width / w, 1080 / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    if size != (w, h):
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    for quality in (88, 73, 55):
        _deadline(until)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        _deadline(until)
        if ok and 0 < encoded.nbytes <= _MAX_JPEG:
            return encoded.tobytes(), size
    raise PlaybackError("limit", "辅助回放图仍超过上限，请降低预览宽度")


def _render(source, index, ms, width):
    try:
        import cv2
    except ImportError:
        raise PlaybackError("unavailable", "辅助回放需要本机 OpenCV 解码支持") from None
    until = monotonic() + _TIMEOUT_MS / 1000
    cap = _open(cv2, source.path)
    try:
        _deadline(until)
        decoded = _read(cv2, cap, source, index, ms, until)
        data, size = _jpeg(cv2, decoded.image, width, until)
    finally:
        cap.release()
    trusted = decoded.method in ("sequential", "sample_anchor")
    index_exact = (
        trusted and decoded.index is not None and (index is None or index == decoded.index)
    )
    time_exact = trusted and decoded.ms is not None and (ms is None or ms == decoded.ms)
    caveats = ["同源重新解码的临时参考图，未经原归档流程，不能替代证据或补计曝光。"]
    if not trusted:
        caveats.append("随机跳转未命中已核对的采样点，帧号与时间戳仅为解码器报告值。")
    if decoded.ms is None:
        caveats.append("解码器未提供源时间戳，未按标称帧率推算。")
    if decoded.index is None:
        caveats.append("解码器未提供可核对的原帧号。")
    if ms is not None and ms != decoded.ms:
        caveats.append("请求位于相邻时间戳之间，显示前一帧，不代表中间时段的实际画面。")
    return PlaybackFrame(
        data,
        index,
        ms,
        decoded.index,
        decoded.ms,
        index_exact,
        time_exact,
        decoded.method,
        *size,
        source.digest,
        hashlib.sha256(data).hexdigest(),
        tuple(caveats),
    )


def validate_target(index, ms, width):
    if (index is None) == (ms is None):
        raise PlaybackError("invalid_target", "请在原帧号与源时间戳中选择一项")
    target = index if index is not None else ms
    if type(target) is not int or not 0 <= target <= 2**31 - 1:
        raise PlaybackError("invalid_target", "帧号或时间戳应为非负整数")
    if type(width) is not int or not 64 <= width <= 1920:
        raise PlaybackError("invalid_target", "辅助回放宽度应为 64 至 1920 像素")

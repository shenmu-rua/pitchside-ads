"""按解码时间网格生成可审计的非重叠半开区间，不把断流当作曝光。"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Generator, Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from statistics import median
from threading import Event
from typing import Literal

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.media import (
    DecodedFrame,
    MediaSample,
    MediaStats,
    _Stream,
    decode_media,
)
from pitchside_ads.football.registry import STAGES
from pitchside_ads.infer.frames import FrameSourceError


def _finish(
    stats: MediaStats, pending: MediaSample, end: int, *, estimated: bool = False
) -> Iterator[MediaSample]:
    if end > pending.start_ms:
        stats.sampled_frames += 1
        yield replace(pending, end_ms=end, end_estimated=estimated)
    else:
        stats.dropped_tails += 1


@STAGES.register(
    "media-sampler",
    description="按解码时间采样比赛录像或获准直播，切镜与断档分段",
    requires=("cv2", "numpy"),
    extra="infer",
)
class MediaSampler:
    def __init__(
        self,
        *,
        sample_fps: float = 5.0,
        max_gap_ms: int = 500,
        cut_threshold: float = 0.42,
        max_duration_ms: int = 0,
        stream_clock: Literal["pts", "arrival"] = "pts",
        timeout_ms: int = 5000,
        max_retries: int = 2,
        retry_ms: int = 500,
    ) -> None:
        if not 0 < sample_fps <= 1000 or not 0 < cut_threshold <= 1:
            raise ConfigError("采样率须在 (0,1000]，切镜阈值须在 (0,1]")
        if max_gap_ms < 1 or max_duration_ms < 0:
            raise ConfigError("间隔上限须为正，时长上限不能为负")
        if not 0 < timeout_ms <= 60000 or not 0 <= retry_ms <= 60000 or not 0 <= max_retries <= 100:
            raise ConfigError("直播超时和重试等待最多 60 秒，额外重试次数须在 0 到 100 之间")
        self.sample_fps, self.cut_threshold = sample_fps, cut_threshold
        self.max_gap_ms, self.max_duration_ms = max_gap_ms, max_duration_ms
        self.timeout_ms, self.max_retries, self.retry_ms = timeout_ms, max_retries, retry_ms
        self.stream_clock = stream_clock

    def __call__(
        self, source: Path | _Stream, stats: MediaStats, stop: Event
    ) -> Generator[MediaSample]:
        frames = decode_media(
            source,
            stats,
            stop,
            timeout_ms=self.timeout_ms,
            max_retries=self.max_retries,
            retry_ms=self.retry_ms,
        )
        try:
            with closing(frames):
                yield from self._sample(frames, stats)
        except ImportError:
            stats.stop_reason = "error"
            raise FrameSourceError("视频采样需要 OpenCV", hint="uv sync --extra infer") from None
        except Exception:
            stats.stop_reason = "error"
            raise

    def _sample(self, frames: Iterator[DecodedFrame], stats: MediaStats) -> Iterator[MediaSample]:
        import cv2

        pending = previous = previous_size = last_ms = limit = None
        cut_id = anchor = last_slot = 0
        intervals = deque(maxlen=9)
        for frame in frames:
            now = frame.ms
            if last_ms is None and self.max_duration_ms:
                limit = now + self.max_duration_ms
            gap = last_ms is not None and (frame.reconnected or now - last_ms > self.max_gap_ms)
            if limit is not None and now >= limit:
                stats.stop_reason, stats.duration_limited = "duration_limit", True
                if gap:
                    stats.gaps += 1
                    stats.gap_ms += limit - last_ms
                yield from _finish(stats, pending, last_ms if gap else limit)
                return
            thumb = cv2.resize(frame.bgr, (32, 18), interpolation=cv2.INTER_AREA)
            size = frame.bgr.shape[:2]
            cut = (
                previous is not None
                and not gap
                and (
                    size != previous_size
                    or sum(cv2.mean(cv2.absdiff(thumb, previous))[:3]) / (3 * 255)
                    >= self.cut_threshold
                )
            )
            if gap:
                stats.gaps += 1
                stats.gap_ms += now - last_ms
                intervals.clear()
            elif last_ms is not None:
                intervals.append(now - last_ms)
            if cut:
                stats.cuts += 1
            if cut or gap:
                cut_id += 1
            if pending is None or cut or gap:
                anchor = now
            slot = math.floor((now - anchor) * self.sample_fps / 1000)
            if pending is None or gap or cut or slot != last_slot:
                if pending is not None:
                    yield from _finish(stats, pending, last_ms if gap else now)
                rgb = Image.fromarray(cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB))
                pending = MediaSample(
                    rgb,
                    frame.index,
                    now,
                    now,
                    cut_id,
                    False,
                    now - last_ms if gap else 0,
                    frame.source_ms,
                )
                last_slot = slot
            previous, previous_size, last_ms = thumb, size, now

        if pending is None:
            return
        if stats.stop_reason != "eof":
            yield from _finish(stats, pending, last_ms)
            return
        if intervals:
            step = round(median(intervals))
        elif stats.nominal_fps:
            step = round(1000 / stats.nominal_fps)
        else:
            raise FrameSourceError("缺少可用的帧间隔，无法估算末帧结束时间")
        end = last_ms + max(1, min(step, self.max_gap_ms))
        if limit is not None and end > limit:
            end = limit
            stats.stop_reason, stats.duration_limited = "duration_limit", True
        yield from _finish(stats, pending, end, estimated=True)

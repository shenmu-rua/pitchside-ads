"""从核验过的原录像即时解码参考图，永不写回归档或改变曝光报告。"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pitchside_ads.football.playback import (
    PlaybackError,
    PlaybackFrame,
    PlaybackSource,
    validate_target,
)
from pitchside_api.errors import ApiError
from pitchside_api.football_inputs import VIDEO_EXT, regular, verified
from pitchside_api.football_store import StoreError

if TYPE_CHECKING:
    from pitchside_api.football_jobs import FootballJobs

_CACHE = 8
_SHA = re.compile("[0-9a-f]{64}")


def _stamp(path: Path) -> tuple:
    """已核对的源文件代际。Windows 的 st_ctime 表示创建时间，另取文件变更时间。"""
    with regular(path).open("rb") as stream:
        stat = os.fstat(stream.fileno())
        changed = stat.st_ctime_ns
        if os.name == "nt":
            import ctypes
            import msvcrt

            # FILE_BASIC_INFO 的第 4 个 LARGE_INTEGER 是 ChangeTime。
            basic = (ctypes.c_longlong * 5)()
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
            if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
                handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)
            ):
                changed = None
            else:
                changed = basic[3] or None
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, changed


@dataclass(slots=True)
class _Source:
    job_id: str
    path: Path
    digest: str
    manifest: str
    stamp: tuple
    decoder: PlaybackSource

    def verify(self):
        if self.stamp != _stamp(self.path):
            raise ApiError(409, "录像在核验后发生变化，请复查原文件")
        # 文件系统时间戳并不保证在原地改写时发生变化，尤其是测试环境和
        # 某些复制/恢复流程可能保留 mtime。每次解码前后都复算登记摘要，
        # 才能拒绝“大小和时间戳都相同但内容已被替换”的源文件。
        verified(self.path, self.digest)


class FootballPlayback:
    """每个 FootballJobs 实例共享一个回放服务。串行处理，繁忙时拒绝排队。"""

    def __init__(self, jobs: FootballJobs):
        self._jobs = jobs
        self._lock = threading.Lock()
        self._current: _Source | None = None
        self._cache: OrderedDict[tuple, PlaybackFrame] = OrderedDict()
        self._closed = False

    def _clear(self):
        self._cache.clear()
        self._current = None

    def close(self):
        with self._lock:
            self._clear()
            self._closed = True

    def _source(self, job_id):
        row = self._jobs.store.get(job_id)
        if row["source_kind"] not in ("file", "video"):
            raise ApiError(409, "仅支持本机原录像，直播和单图请查看已保存的证据")
        summary = row["summary"]
        digest = summary.get("source_sha256")
        if row["status"] != "finished" or not isinstance(digest, str) or not _SHA.fullmatch(digest):
            raise ApiError(409, "回放需要已完成并登记原录像摘要的任务")
        if self._current is not None and self._current.job_id == job_id:
            if self._current.digest != digest or self._current.manifest != summary["frames_sha256"]:
                raise ApiError(409, "当前任务的源摘要或帧清单登记已改变")
            self._current.verify()
            return self._current
        self._clear()
        path = self._jobs.source(job_id)
        if path.suffix not in VIDEO_EXT:
            raise ApiError(409, "当前任务没有受控原录像")
        stamp = _stamp(path)
        # 首次绑定在文件代际检查之间再次验源，避免首次路径查找与打开之间发生替换。
        verified(path, digest)
        frames = self._jobs._frames(row)
        anchors = {r["source_ms"]: r["frame_index"] for r in frames if r["source_ms"] is not None}
        source = _Source(
            job_id,
            path,
            digest,
            summary["frames_sha256"],
            stamp,
            PlaybackSource(path, digest, anchors),
        )
        source.verify()
        self._current = source
        return source

    def frame(
        self,
        job_id: str,
        *,
        frame_index: int | None = None,
        time_ms: int | None = None,
        max_width: int = 1280,
    ) -> PlaybackFrame:
        """按原帧号或源时间取画面。两者只能提供一个，不接受外部路径或地址。"""
        try:
            validate_target(frame_index, time_ms, max_width)
        except PlaybackError as exc:
            raise ApiError(400, str(exc)) from None
        if not self._lock.acquire(blocking=False):
            raise ApiError(429, "上一帧仍在解码，请稍后提交最后一次定位")
        try:
            if self._closed:
                raise ApiError(503, "回放服务已关闭")
            source = self._source(job_id)
            key = (frame_index, time_ms, max_width)
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            preview = source.decoder.frame(*key)
            source.verify()
            self._cache[key] = preview
            if len(self._cache) > _CACHE:
                self._cache.popitem(last=False)
            return preview
        except PlaybackError as exc:
            self._clear()
            status = {
                "invalid_target": 400,
                "invalid_media": 409,
                "out_of_range": 416,
                "limit": 413,
                "unavailable": 503,
            }
            raise ApiError(status[exc.kind], str(exc)) from None
        except (ApiError, StoreError):
            self._clear()
            raise
        except Exception:
            self._clear()
            raise ApiError(409, "录像核验或解码失败，请核对源文件、封装和本机解码支持") from None
        finally:
            self._lock.release()

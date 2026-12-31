"""本机单进程足球分析队列。上传、运行和排队共用有界容量，模型仅在单个后台线程加载。"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
from time import monotonic
from typing import BinaryIO
from uuid import uuid4

from PIL import Image, ImageOps

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_bytes
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.football.analysis import (
    AnalysisCancelled,
    AnalysisConfig,
    load_cross_gallery,
    load_ocr,
    load_scoreboard,
    load_temporal,
    run_analysis,
)
from pitchside_ads.football.exposure import Rate, Rules
from pitchside_ads.football.media import MediaReader, open_media, stream_source
from pitchside_api.config import MAX_IMAGE_BYTES, MAX_PIXELS, MB
from pitchside_api.errors import ApiError
from pitchside_api.football_gallery import import_gallery, materialize
from pitchside_api.football_inputs import (
    IMAGE_EXT,
    VIDEO_EXT,
    Upload,
    job_dir,
    local,
    source_file,
    stream_presets,
    upload,
)
from pitchside_api.football_models import FootballModels
from pitchside_api.football_reports import (
    MAX_MANIFEST,
    MAX_REPORT,
    FootballReports,
    brief,
    pricing,
    summarize,
    text,
)
from pitchside_api.football_store import StoreConflict, StoreError, _json, _safe

_MAX_MS = 3 * 60 * 60 * 1000
_MAX_FPS = 30
_MAX_FRAMES = 18_000
_SOFT_BYTES = MAX_MANIFEST - 4 * MB
_MAX_CANDIDATES = 32_000


@dataclass(slots=True)
class _Task:
    job_id: str
    stream: bool
    cancel: Event = field(default_factory=Event)
    stop_reading: Event = field(default_factory=Event)
    stage: str = "准备分析"
    marks: dict[str, bytes] | None = None
    live_source: object | None = field(default=None, repr=False)
    preview: bytes | None = field(default=None, repr=False)


@dataclass(slots=True)
class _Budget:
    count: int = 0
    size: int = 2
    candidates: int = 0

    def __call__(self, frame: dict) -> bool:
        self.size += len(canonical_json(frame).encode("utf-8")) + int(self.count > 0)
        self.count += 1
        self.candidates += len(frame["logos"])
        if self.size > MAX_MANIFEST:
            raise ApiError(413, "单帧内容超过清单的剩余容量")
        return (
            self.count < _MAX_FRAMES
            and self.size < _SOFT_BYTES
            and self.candidates < _MAX_CANDIDATES
        )


class _Progress:
    def __init__(self, store, job_id):
        self.store = store
        self.job_id = job_id
        self.latest = None
        self.last = None

    def __call__(self, **progress):
        self.latest = progress
        if self.last is None or monotonic() - self.last >= 0.25:
            self.flush()

    def flush(self):
        if self.latest is not None:
            self.store.progress(self.job_id, **self.latest)
            self.last = monotonic()
            self.latest = None


def _samples(reader, task):
    for sample in reader:
        if sample.image.width * sample.image.height > MAX_PIXELS:
            raise ApiError(413, "采样帧分辨率过大")
        if task.stream:
            task.preview = ImageOps.pad(
                sample.image.convert("RGB"), (768, 432), color="black"
            ).tobytes()
        yield sample
    if (
        task.stream
        and task.stop_reading.is_set()
        and not task.cancel.is_set()
        and reader.stats.stop_reason == "stopped"
    ):
        reader.stats.stop_reason = "operator_stop"


class FootballJobs(FootballReports):
    """每个资料根目录只由一个服务进程和一个 FootballJobs 实例持有。"""

    def __init__(
        self,
        root: Path,
        *,
        models: FootballModels | None = None,
        streams: dict[str, str] | None = None,
        max_pending: int = 4,
        max_upload_bytes: int = 8 * 1024**3,
        max_evidence_bytes: int = 512 * MB,
    ):
        if (
            type(max_pending) is not int
            or not 0 <= max_pending <= 64
            or type(max_upload_bytes) is not int
            or max_upload_bytes < 1
            or type(max_evidence_bytes) is not int
            or max_evidence_bytes < 0
        ):
            raise ApiError(400, "队列及文件大小上限配置无效")
        self._streams = stream_presets(streams)
        self.models = models if models is not None else FootballModels()
        self._max_pending = max_pending
        self._upload = max_upload_bytes
        self._evidence = max_evidence_bytes
        marks = os.environ.get("PITCHSIDE_FOOTBALL_MARKS")
        self._marks = hashlib.sha256(Path(marks).read_bytes()).hexdigest() if marks else None
        self._edge_recheck = os.environ.get("PITCHSIDE_FOOTBALL_EDGE_RECHECK") == "1"
        self._edge_review = os.environ.get("PITCHSIDE_FOOTBALL_EDGE_REVIEW") == "1"
        self._vote_detail = os.environ.get("PITCHSIDE_FOOTBALL_VOTE_DETAIL") == "1"
        self._vote_choice = os.environ.get("PITCHSIDE_FOOTBALL_VOTE_CHOICE")
        ocr = os.environ.get("PITCHSIDE_FOOTBALL_OCR")
        self._ocr = load_ocr(ocr) if ocr is not None else None
        self._ocr_weights = os.environ.get("PITCHSIDE_FOOTBALL_OCR_WEIGHTS")
        cross = os.environ.get("PITCHSIDE_FOOTBALL_CROSS_GALLERY")
        self._cross = load_cross_gallery(cross) if cross is not None else None
        if (self._ocr or self._cross) and not self._ocr_weights:
            raise ConfigError("缺少本地 OCR 权重配置")
        temporal = os.environ.get("PITCHSIDE_FOOTBALL_TEMPORAL")
        self._temporal = load_temporal(temporal) if temporal is not None else None
        layout = os.environ.get("PITCHSIDE_FOOTBALL_SCOREBOARD")
        self._scoreboard = load_scoreboard(layout) if layout is not None else None
        ratio = os.environ.get("PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO")
        self._visibility = None
        if ratio is not None:
            try:
                value = float(ratio)
            except ValueError:
                value = math.nan
            if not 0 < value <= 1:
                raise ApiError(400, "栏面最低占比须在 (0, 1] 内")
            self._visibility = {"min_area_ratio": value}
        self._changed = Condition()
        self._queue: deque[_Task] = deque()
        self._active: _Task | None = None
        self._publishing = False
        self._reserved = 0
        self._closed = False
        super().__init__(root)
        self.recovered = self.store.recover()
        self._recover_exports()
        self._worker = Thread(target=self._work, name="football-analysis", daemon=True)
        self._worker.start()

    @property
    def vote_review_enabled(self) -> bool:
        return self._vote_choice is not None

    def catalog(self) -> dict:
        catalog = self.models.catalog()
        if self.vote_review_enabled:
            catalog = {
                **catalog,
                "board": [
                    item
                    for item in catalog["board"]
                    if not item["id"].startswith("bundle:board-seed-")
                ],
            }
        return {
            **catalog,
            "streams": sorted(self._streams),
            "limits": {
                "max_pending": self._max_pending,
                "max_upload_bytes": self._upload,
                "max_image_bytes": min(MAX_IMAGE_BYTES, self._upload),
                "max_evidence_bytes": self._evidence,
                "max_duration_ms": _MAX_MS,
                "max_frames": _MAX_FRAMES,
                "max_sample_fps": _MAX_FPS,
                "video_extensions": list(VIDEO_EXT),
                "image_extensions": list(IMAGE_EXT),
            },
        }

    def _available(self):
        if self._closed:
            raise ApiError(503, "足球分析服务已关闭")

    @contextmanager
    def _reserve(self):
        with self._changed:
            self._available()
            if (
                self._reserved + len(self._queue) + int(self._active is not None)
                >= self._max_pending + 1
            ):
                raise ApiError(429, "足球分析队列已满，请稍后重试")
            self._reserved += 1
        try:
            yield
        finally:
            with self._changed:
                self._reserved -= 1
                self._changed.notify_all()

    def submit_file(self, file: BinaryIO, *, filename: str, **options) -> dict:
        with self._reserve(), upload(self.root, file, filename, self._upload) as asset:
            return self._submit(asset, None, **options)

    def submit_stream(self, stream_id: str, **options) -> dict:
        if type(stream_id) is not str or stream_id not in self._streams:
            raise ApiError(400, "只能选择本机服务已登记的直播别名")
        with self._reserve():
            return self._submit(None, stream_id, **options)

    def submit_direct(self, address: str, **options) -> dict:
        try:
            if not isinstance(address, str) or len(address) > 2048:
                raise ValueError
            source = stream_source("direct", {"direct": address})
        except (ValueError, ConfigError):
            raise ApiError(
                422, "请输入 HTTP、HTTPS 或 RTSP 媒体直链，不能包含账号、查询参数或片段"
            ) from None
        with self._reserve():
            return self._submit(None, "direct-" + uuid4().hex, live_source=source, **options)

    def live_preview(self, job_id: str) -> bytes | None:
        with self._changed:
            task = self._active
            if task and task.stream and task.job_id == job_id:
                return task.preview
        return None

    def _submit(
        self,
        asset: Upload | None,
        stream_id: str | None,
        *,
        board: str,
        logo: str | None = None,
        brand: str | None = None,
        device: str = "cpu",
        title: str | None = None,
        match_id: str | None = None,
        match_name: str | None = None,
        sample_fps: float = 2.0,
        max_duration_ms: int | None = None,
        rules: dict | None = None,
        rates: list[dict] | None = None,
        mark_archive: BinaryIO | None = None,
        live_source: object | None = None,
    ) -> dict:
        kind = asset.kind if asset else "stream"
        duration = _MAX_MS if max_duration_ms is None else max_duration_ms
        if type(sample_fps) not in (float, int) or not 0 < sample_fps <= _MAX_FPS:
            raise ApiError(400, "采样率应大于零且不超过每秒 30 帧")
        if type(duration) is not int or not 0 < duration <= _MAX_MS:
            raise ApiError(400, "分析时长须为正整数毫秒，最多三小时")
        if kind == "image" and rates:
            raise ApiError(400, "单图不支持计时或费率")
        job_id = uuid4().hex
        default = {"file": "比赛录像", "image": "单帧定位", "stream": "直播片段"}[kind]
        title = text(title) if title is not None else f"{default} {job_id[:8]}"
        match_id = text(match_id, 100) if match_id is not None else job_id
        match_name = text(match_name) if match_name is not None else title
        policy, prices = pricing(rules, rates)
        config = {
            "source": asset.receipt() if asset else {"stream_id": stream_id},
            "models": self.models.snapshot(board=board, logo=logo, brand=brand, device=device),
            "media": {"sample_fps": float(sample_fps), "max_duration_ms": duration},
            "max_evidence_bytes": self._evidence,
            "rules": asdict(policy),
            "rates": [asdict(p) for p in prices],
        }
        if logo and self._edge_recheck:
            config["board_logos"] = {"edge_recheck": True}
        digest, marks = self._marks, None
        if mark_archive is not None:
            if not logo:
                raise ApiError(400, "本场图库需要标志检测")
            digest, marks = import_gallery(mark_archive)
            if kind == "file" and brand is None:
                config.setdefault("board_logos", {}).update(
                    match_marks=True, edge_review=self._edge_review
                )
        if logo and digest:
            config.setdefault("board_logos", {})["marks_sha256"] = digest
        if logo and brand and self._edge_review:
            config.setdefault("board_logos", {})["edge_review"] = True
        if (
            kind == "file"
            and logo
            and self._temporal
            and (config["models"].get("brand") or {}).get("suggestion")
        ):
            config["temporal"] = self._temporal
        if (
            kind == "file"
            and logo
            and self._ocr
            and (config["models"].get("brand") or {}).get("suggestion")
        ):
            config["ocr"] = self._ocr
        info = config["models"].get("brand") or {}
        if (
            kind == "file"
            and logo
            and self._cross
            and info.get("suggestion")
            and info.get("gallery_sha256") == self._cross["gallery_sha256"]
        ):
            config.pop("ocr", None)
            config.pop("temporal", None)
            config["cross_gallery"] = self._cross
        if logo and self._scoreboard:
            config.setdefault("board_logos", {})["scoreboard"] = self._scoreboard
        if self._visibility:
            config["board_visibility"] = dict(self._visibility)
        if logo and brand and self.vote_review_enabled:
            if not self._visibility:
                raise ApiError(400, "追加复核需要服务明确设置栏面最低占比")
            config["vote_review"] = self.models.vote_snapshot(config["models"], self._vote_choice)
            if self._vote_detail and kind == "file":
                config.setdefault("board_logos", {})["detail_recheck"] = True
        folder = job_dir(self.root, job_id)
        with self._changed:
            self._available()
            row = self.store.create(
                job_id,
                match_id=match_id,
                match_name=match_name,
                source_kind=kind,
                title=title,
                video_id=job_id,
                config=config,
            )
            try:
                folder.mkdir()
                if asset:
                    asset.path.rename(folder / asset.path.name)
            except OSError:
                self.store.fail(job_id, "无法保存原文件")
                raise ApiError(409, "无法写入任务目录，请检查权限和可用空间") from None
            self._queue.append(
                _Task(job_id, kind == "stream", marks=marks, live_source=live_source)
            )
            self._changed.notify_all()
            return brief(row)

    def cancel(self, job_id: str) -> dict:
        with self._changed:
            row = self.store.cancel(job_id)
            if self._active and self._active.job_id == job_id:
                self._active.cancel.set()
                self._active.stop_reading.set()
            else:
                pending = next((task for task in self._queue if task.job_id == job_id), None)
                if pending:
                    self._queue.remove(pending)
            self._changed.notify_all()
            return brief(row)

    def stop(self, job_id: str) -> dict:
        """只结束已有有效采样的直播。停止解码后仍须完成计算、验源和报告发布。"""
        with self._changed:
            task = self._active
            row = self.store.get(job_id)
            if (
                not task
                or task.job_id != job_id
                or not task.stream
                or row["status"] != "running"
                or not row["processed_frames"]
            ):
                raise StoreConflict("只能结束已有有效采样的直播，其他情况请使用取消")
            task.stop_reading.set()
            return brief(row)

    def close(self) -> None:
        with self._changed:
            self._closed = True
            for task in list(self._queue) + ([self._active] if self._active else []):
                task.cancel.set()
                task.stop_reading.set()
                with suppress(StoreError):
                    self.store.cancel(task.job_id)
            self._queue.clear()
            self._changed.notify_all()
            self._changed.wait_for(lambda: not self._reserved)
        self._worker.join()
        with self._changed:
            self._changed.wait_for(lambda: not self._publishing)

    def _archive_initial(self, job_id):
        try:
            self._automatic(job_id, 1)
        finally:
            with self._changed:
                self._publishing = False
                self._changed.notify_all()

    def _schedule_archive(self, job_id):
        # At most one archive and one analysis. Never accumulate a second delivery queue.
        with self._changed:
            self._changed.wait_for(lambda: not self._publishing)
            self._publishing = True
            try:
                Thread(
                    target=self._archive_initial,
                    args=(job_id,),
                    name="football-archive",
                    daemon=True,
                ).start()
            except RuntimeError:
                self._publishing = False
            else:
                self._changed.wait_for(lambda: not self._publishing or self._queue or self._closed)
                return
        self._automatic(job_id, 1)

    def _work(self):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._queue)
                if self._closed:
                    return
                task = self._active = self._queue.popleft()
            try:
                self.store.start(task.job_id)
                self._analyze(task)
            except Exception:
                # 解码器、权重和第三方异常可能带有来源及路径。只记录本地固定阶段。
                with suppress(StoreError):
                    if task.cancel.is_set():
                        self.store.cancel(task.job_id)
                    else:
                        self.store.fail(
                            task.job_id, f"{task.stage}失败，请核对来源、配置与本机空间"
                        )
            finally:
                with self._changed:
                    self._active = None
                    self._changed.notify_all()

    @contextmanager
    def _media(self, task, row, folder):
        config = row["config"]
        receipt = config["source"]
        if task.stream:
            source = task.live_source or self._streams[receipt["stream_id"]]
        else:
            source = source_file(folder, receipt)
        if row["source_kind"] == "image":
            with Image.open(source) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise ApiError(415, "单图不能包含动画")
                with ImageOps.exif_transpose(image) as oriented:
                    yield {"source": oriented}
            return
        with open_media(source, stop=task.stop_reading, **config["media"]) as reader:
            yield {"reader": MediaReader(reader.stats, _samples(reader, task))}

    def _analyze(self, task):
        job_id = task.job_id
        folder = job_dir(self.root, job_id)
        row = self.store.get(job_id, detail=True)
        config = row["config"]
        task.stage = "加载或核验模型"
        loaded = self.models.load(config["models"])
        vote = None
        if "vote_review" in config:
            if self._vote_choice is None or not config.get("board_visibility"):
                raise ApiError(400, "追加复核配置缺失")
            vote = self.models.load_vote_review(
                config["models"], self._vote_choice, config["vote_review"]
            )
        progress = _Progress(self.store, job_id)
        task.stage = "解码或逐帧分析"
        with TemporaryDirectory(dir=local(self.root), prefix=".analysis-") as tmp:
            stage = Path(tmp)
            with self._media(task, row, folder) as media, TemporaryDirectory() as templates:
                locator = dict(config.get("board_logos", {}))
                if task.marks:
                    locator["marks_file"] = str(materialize(task.marks, Path(templates)))
                result = run_analysis(
                    media_root=stage,
                    video_id=row["video_id"],
                    board=loaded.board,
                    logo=loaded.logo,
                    gallery=loaded.brand,
                    rules=Rules(**config["rules"]),
                    rates=[Rate(**v) for v in config["rates"]],
                    source_sha256=config["source"].get("sha256"),
                    config=AnalysisConfig(
                        max_evidence_bytes=config["max_evidence_bytes"],
                        temporal=config.get("temporal"),
                        ocr=config.get("ocr"),
                        cross_gallery=config.get("cross_gallery"),
                        board_logos=locator,
                        board_visibility=config.get("board_visibility"),
                    ),
                    stop=task.cancel,
                    on_progress=progress,
                    on_frame=_Budget(),
                    **({"vote_review": vote} if vote is not None else {}),
                    **(
                        {
                            "ocr_video": source_file(folder, config["source"]),
                            "ocr_weights": Path(self._ocr_weights),
                        }
                        if (config.get("ocr") or config.get("cross_gallery")) and self._ocr_weights
                        else {}
                    ),
                    **media,
                )
            progress.flush()
            task.stage = "复查来源或模型"
            if not task.stream:
                source_file(folder, config["source"])
            loaded.verify()
            if vote is not None:
                vote.verify()
                del vote
            devices = {}
            for key in ("board", "logo", "brand"):
                observed = getattr(getattr(loaded, key, None), "device", None)
                value = str(observed)
                devices[key] = value if re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", value) else None
            del loaded
            task.stage = "核对报告及证据清单"
            summary = summarize({**result.summary, "runtime_devices": devices}, result.report)
            if len(_json(result.observations).encode("utf-8")) > MAX_REPORT:
                raise ApiError(413, "观察记录超过可复核范围")
            frames = _safe(canonical_json(result.frames)).encode("utf-8")
            if (
                len(frames) > MAX_MANIFEST
                or hashlib.sha256(frames).hexdigest() != summary["frames_sha256"]
            ):
                raise StoreError("帧记录大小或摘要无效")
            atomic_write_bytes(stage / "frames.json", frames)
            task.stage = "保存分析结果"
            with self._changed:
                if task.cancel.is_set():
                    raise AnalysisCancelled("足球分析已取消")
                self._commit(job_id, stage, job_dir(self.root, job_id), result, summary)
        del result, frames
        self._schedule_archive(job_id)

    def _commit(self, job_id, stage, folder, result, summary):
        moved = []
        try:
            for name in ("frames", "frames.json"):
                dst = local(folder / name)
                if dst.exists():
                    raise StoreConflict("已有同名证据，请检查任务目录")
                (stage / name).rename(dst)
                moved.append(dst)
            self.store.finish(
                job_id, result.report, observations=result.observations, summary=summary
            )
        except BaseException:
            for path in reversed(moved):
                path.rename(stage / path.name)
            raise

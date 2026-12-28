"""G47、V04、E04 合成直播的重复重连与时间采样对照。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from math import ceil
from pathlib import Path
from socketserver import TCPServer
from statistics import mean, median, pstdev
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, perf_counter_ns, process_time_ns, sleep
from types import SimpleNamespace
from zipfile import ZipFile

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import new_run_id
from pitchside_ads.common.paths import run_dir
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export_verify import verify_bundle
from pitchside_ads.football.media import open_media, stream_source
from pitchside_ads.football.plugins.brand_dino import BrandMatch
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.tracks import Event as ExposureEvent
from pitchside_ads.football.tracks import events_from_report
from pitchside_ads.infer.frames import FrameSourceError
from pitchside_api.errors import ApiError
from pitchside_api.football_inputs import local
from pitchside_api.football_jobs import FootballJobs

HOST = "127.0.0.1"
ALIAS = "pulse"
ROUTE = "/synthetic.avi"
SIZE = (96, 48)
SOURCE_FPS = 20
STEP = 1000 // SOURCE_FPS
RATES = (2, 5, 10, 20)
SPAN = 2000
SEGMENTS = (
    ((100, 250), (450, 850), (1150, 1350), (1500, 2000)),
    ((0, 500), (750, 850), (900, 1300), (1500, 2000)),
    ((0, 300), (500, 700), (850, 1050), (1300, 1450), (1600, 1950)),
)
DURATION = SPAN * len(SEGMENTS)
GAP_LIMIT = SPAN + 200
DELAYS = (0, 100, 300)
RULES = {"version": "synthetic-timing-v1", "min_clarity": 0, "min_duration_ms": 1}


class ProbeError(Exception):
    """Only fixed, non-sensitive diagnostics may cross the worker boundary."""


def _check(ok, message):
    if not ok:
        raise ProbeError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _visible(ms):
    index, offset = divmod(ms, SPAN)
    return index < len(SEGMENTS) and any(a <= offset < b for a, b in SEGMENTS[index])


def _avi(root, offset, count):
    import cv2
    import numpy as np

    path = root / f"video-{offset}-{count}.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), SOURCE_FPS, SIZE
    )
    try:
        _check(writer.isOpened(), "无法生成合成 MJPEG AVI")
        frame = np.empty((SIZE[1], SIZE[0], 3), dtype=np.uint8)
        for i in range(count):
            frame[:] = (32, 36, 32)
            frame[8:32, 4:92] = (74, 74, 74)
            if _visible(offset + i * STEP):
                frame[11:29, 8:32] = (15, 28, 240)
            writer.write(frame)
    finally:
        writer.release()
    return path.read_bytes()


def _prefix(avi, count):
    """Interrupt only at a complete MJPEG frame, before the advertised body ends."""
    pos = avi.index(b"movi") + 4
    for _ in range(count):
        _check(avi[pos : pos + 4] in (b"00dc", b"00db"), "合成 AVI 帧边界异常")
        size = int.from_bytes(avi[pos + 4 : pos + 8], "little")
        pos += 8 + size + size % 2
    _check(pos < len(avi) and avi[pos : pos + 4] in (b"00dc", b"00db"), "需要下一帧作为截断点")
    return avi[:pos]


@dataclass(frozen=True)
class _Reply:
    body: bytes
    declared: int
    delay_ms: int = 0
    pause_at: int = 0


def _sources(root):
    file = _avi(root, 0, DURATION // STEP)
    live = _avi(root, 0, DURATION // STEP + 1)
    split = []
    for k, delay in enumerate(DELAYS):
        broken = k < len(DELAYS) - 1
        count = SPAN // STEP + 1
        full = _avi(root, k * SPAN, count + (5 if broken else 0))
        split.append(_Reply(_prefix(full, count) if broken else full, len(full), delay))
    return file, [_Reply(live, len(live))], split


class _Server(TCPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        self.failed = True


class _Send(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(2)
        super().setup()

    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        if (
            self.client_address[0] != HOST
            or self.path != ROUTE
            or self.headers.get_all("Host") != [f"{HOST}:{server.server_address[1]}"]
            or any(h in self.headers for h in ("Authorization", "Proxy-Authorization", "Cookie"))
            or self.headers.get("Range") not in (None, "bytes=0-")
            or len(server.calls) >= len(server.plan)
        ):
            server.failed = True
            self.send_error(400)
            return
        reply = server.plan[len(server.calls)]
        call = {"received_ns": perf_counter_ns()}
        server.calls.append(call)
        if server.done.wait(reply.delay_ms / 1000):
            return
        call["start_ns"] = perf_counter_ns()
        with suppress(BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.send_response(200)
            self.send_header("Content-Type", "video/x-msvideo")
            self.send_header("Content-Length", str(reply.declared))
            self.send_header("Connection", "close")
            self.end_headers()
            if reply.pause_at:
                self.wfile.write(reply.body[: reply.pause_at])
                if not server.resume.wait(4):
                    server.failed = True
                    return
            self.wfile.write(reply.body[reply.pause_at :])
        call["end_ns"] = perf_counter_ns()


@contextmanager
def _feed(plan):
    """One ephemeral IPv4-only listener, no filesystem routes, DNS lookup or redirects."""
    with _Server((HOST, 0), _Send) as server:
        server.plan, server.calls, server.failed = plan, [], False
        server.done, server.resume = Event(), Event()
        server.timeout = 0.05

        def listen():
            limit = monotonic() + 25
            while not server.done.is_set() and monotonic() < limit:
                server.handle_request()

        listener = Thread(target=listen, name="synthetic-stream", daemon=True)
        listener.start()
        try:
            port = server.server_address[1]
            yield server, {ALIAS: f"http://{HOST}:{port}{ROUTE}"}
        finally:
            server.resume.set()
            server.done.set()
            listener.join(3)
            _check(not listener.is_alive(), "未能关闭临时 HTTP 监听线程")
        _check(not server.failed and len(server.calls) == len(plan), "临时 HTTP 请求次数或格式异常")


class _Board:
    task, device = "segment", "cpu"

    def predict(self, image, size):
        import numpy as np

        _check(image.size == size == SIZE, "合成画面尺寸异常")
        mask = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
        mask[8:32, 4:92] = True
        return mask


class _Logo:
    task, device = "obb", "cpu"

    def predict(self, image, size):
        # Only use decoded RGB pixels. Never look up a frame number or labelled start.
        red, green, _ = image.getpixel((15, 11))
        if red > 160 and green < 100:
            return [{"quad": [5, 4, 25, 4, 25, 19, 5, 19], "score": 1.0}]
        return []


class _Gallery:
    device = "cpu"

    def match(self, crops):
        return [BrandMatch("matched", brand_id=ALIAS, best_id=ALIAS, score=1.0) for _ in crops]

    def evidence(self):
        return {"references": 1, "brands": 1}


class _Models:
    def snapshot(self, *, board, logo, brand, device):
        _check(
            (board, logo, brand, device) == ("mock-board", "mock-logo", "mock-red", "cpu"),
            "仅允许固定 CPU 合成模型",
        )
        return {"device": "cpu", "synthetic": True}

    def load(self, snapshot):
        _check(snapshot == {"device": "cpu", "synthetic": True}, "合成模型配置改变")
        return SimpleNamespace(board=_Board(), logo=_Logo(), brand=_Gallery(), verify=lambda: None)


class _TimedJobs(FootballJobs):
    def _automatic(self, job_id, revision):
        self.export_start = perf_counter_ns()
        super()._automatic(job_id, revision)


def _archive(service, row):
    _check(row["status"] == "finished", "合成分析任务未完成")
    _check(row["export_status"] != "failed", "分析已完成，但报告自动导出失败")
    _check(row["export_status"] == "ready", "分析完成后未收到报告发布确认")
    _check(len(row["exports"]) == 1, "自动导出的核验包数量不为一")
    entry = row["exports"][0]
    archive = service.archive(row["id"], entry["archive"])
    folder = archive.with_suffix("")
    checked = verify_bundle(folder, manifest_sha256=entry["manifest_sha256"])
    files = {
        f.relative_to(folder).as_posix(): hash_file(f) for f in folder.rglob("*") if f.is_file()
    }
    with ZipFile(archive) as zipped:
        _check(
            len(zipped.namelist()) == len(files)
            and set(zipped.namelist()) == files.keys()
            and all(_sha(zipped.read(name)) == digest for name, digest in files.items()),
            "ZIP 成员与已核验目录不一致",
        )
        facts = json.loads(zipped.read("facts.json"))
    _check(
        facts["job"]["video_id"] == row["id"]
        and facts["summary"]["media"] == row["summary"]["media"]
        and facts["frames"] == service.frames(row["id"], limit=200)["items"]
        and facts["observations"] == row["observations"]
        and facts["report"] == row["report"]
        and HOST not in json.dumps([facts, row]),
        "直播地址泄漏或任务、观察、时间、归档不一致",
    )
    return facts["frames"], {
        "manifest_sha256": checked["manifest_sha256"],
        "archive_sha256": entry["archive_sha256"],
        "files": checked["file_count"],
        "verified": True,
    }


def _submit(service, rate, case, file, server):
    settings = dict(
        board="mock-board",
        logo="mock-logo",
        brand="mock-red",
        device="cpu",
        sample_fps=rate,
        rules=RULES,
    )
    if case == "file":
        return service.submit_file(BytesIO(file), filename="synthetic.avi", **settings)["id"]
    job = service.submit_stream(
        ALIAS,
        max_duration_ms={"continuous": DURATION, "gap_limit": GAP_LIMIT}.get(case, 30000),
        **settings,
    )["id"]
    if case == "stop":
        deadline = monotonic() + 3
        while not service.get(job)["processed_frames"] and monotonic() < deadline:
            sleep(0.01)
        try:
            service.stop(job)
        finally:
            server.resume.set()
    return job


def _execute(root, rate, case, file, server, presets):
    service = _TimedJobs(root, models=_Models(), streams=presets)
    try:
        start, cpu = perf_counter_ns(), process_time_ns()
        job = _submit(service, rate, case, file, server)
        with service._changed:
            _check(
                service._changed.wait_for(
                    lambda: not service._active and not service._queue, timeout=25
                ),
                "合成任务未按时退出",
            )
        end, used = perf_counter_ns(), process_time_ns() - cpu
        row = service.get(job, detail=True)
        try:
            frames, archive = _archive(service, row)
        except ProbeError as exc:
            raise ProbeError(f"{case} / {rate} fps：{exc}") from None
        _check(
            case == "file" or row["config"]["source"] == {"stream_id": ALIAS},
            "直播任务须只登记别名",
        )
        timing = {
            "through_commit_ms": (service.export_start - start) / 1e6,
            "export_ms": (end - service.export_start) / 1e6,
            "total_ms": (end - start) / 1e6,
            "cpu_ms": used / 1e6,
        }
        return row, frames, archive, timing
    finally:
        service.close()
        _check(not service._worker.is_alive(), "合成任务线程未关闭")


def _truth(video, gaps, end):
    spans = []
    for i, group in enumerate(SEGMENTS):
        offset = i * SPAN + sum(gaps[:i])
        for a, b in group:
            start, stop = offset + a, min(offset + b, end)
            if start >= stop:
                continue
            if spans and spans[-1].end_ms == start:
                start = spans.pop().start_ms
            spans.append(ExposureEvent(video, ALIAS, start, stop))
    return spans


def _overlap(left, right):
    return sum(max(0, min(b, d) - max(a, c)) for a, b in left for c, d in right)


def _score(report, gaps, end, rate):
    truth = _truth(report["video_id"], gaps, end)
    predicted = events_from_report(report)
    stats = STAGES.get("event-eval")(min_iou=0.5)(predicted, truth)
    actual = [[e.start_ms, e.end_ms] for e in predicted]
    labelled = [[e.start_ms, e.end_ms] for e in truth]
    overlap = _overlap(actual, labelled)
    summary = stats["summary"]
    _check(report["known_ms"] == summary["predicted_ms"], "报告中的曝光时长与事件并集不符")
    if rate == SOURCE_FPS:
        _check(labelled == actual and summary["fn"] == summary["fp"] == 0, "全帧基线未复原合成真值")
    return {
        "metrics": {
            **summary,
            "missed_ms": summary["truth_ms"] - overlap,
            "extra_ms": summary["predicted_ms"] - overlap,
        },
        "predicted": actual,
        "truth": labelled,
    }


def _check_timeline(row, frames, case, rate, calls):
    split = case == "reconnect"
    file = case == "file"
    summary, report = row["summary"], row["report"]
    media = summary["media"]
    reason = {
        "continuous": "duration_limit",
        "file": "eof",
        "reconnect": "disconnected",
        "stop": "operator_stop",
    }[case]
    breaks = [i for i, f in enumerate(frames) if f["gap_before_ms"]]
    gaps = [frames[i]["gap_before_ms"] for i in breaks]
    expected_breaks = len(SEGMENTS) - 1 if split else 0
    _check(
        len(frames) > 0
        and media["stop_reason"] == reason
        and media["kind"] == ("file" if file else "stream")
        and media["time_base"] == "opencv_pos_msec"
        and not media["clock_estimated"]
        and media["first_ms"] == 0
        and media["cuts"] == 0
        and media["sample_fps"] == rate
        and media["nominal_fps"] == SOURCE_FPS
        and len(frames) == media["sampled_frames"]
        and media["retries"]
        == media["reconnects"]
        == media["gaps"]
        == summary["gaps"]
        == len(gaps)
        == expected_breaks
        and media["disconnects"] == (len(SEGMENTS) if split else 0)
        and media["gap_ms"] == summary["gap_ms"] == sum(gaps)
        and summary["evidence_complete"]
        and not summary["calibrated"]
        and summary["coverage_complete"] == file,
        "流状态、时钟或完整性与合成场景不符",
    )
    if case == "stop":
        end = media["last_ms"]
        _check(0 < end < DURATION, "手动结束须保留部分有效采样")
    else:
        end = DURATION + sum(gaps)
        extra = len(SEGMENTS) if split else int(not file)
        _check(
            media["decoded_frames"] == DURATION // STEP + extra
            and media["dropped_tails"] == (len(SEGMENTS) if split else 0)
            and media["last_ms"] == end - (STEP if file else 0)
            and len(frames) == DURATION * rate // 1000,
            "解码总数、采样总数或尾帧处理异常",
        )
    width = 1000 // rate
    for i, (frame, obs) in enumerate(zip(frames, row["observations"], strict=True)):
        position = i * width
        part = position // SPAN if split else 0
        left = position + sum(gaps[:part])
        right = min(end, left + width)
        _check(
            frame["source_ms"] == position - part * SPAN
            and frame["frame_index"] == position // STEP + part
            and frame["cut_id"] == part
            and frame["start_ms"] == obs["start_ms"] == left
            and frame["end_ms"] == obs["end_ms"] == right
            and frame["end_estimated"] == (file and i == len(frames) - 1)
            and bool(obs["candidates"]) == _visible(position)
            and all(c["brand_id"] == ALIAS for c in obs["candidates"]),
            "采样帧、合成色块、原始 PTS 或报告观察区间不一致",
        )
    observed = sum(f["end_ms"] - f["start_ms"] for f in frames)
    _check(
        observed == end - sum(gaps) == report["observed_ms"] == report["board_visible_ms"]
        and frames[-1]["end_ms"] == end,
        "观测时长或结尾与已接收区间不符",
    )
    score = _score(report, gaps, end, rate)
    boundaries = []
    for k, i in enumerate(breaks, 1):
        before, after = frames[i - 1], frames[i]
        left, right = before["end_ms"], after["start_ms"]
        silent = (calls[k]["start_ns"] - calls[k - 1]["end_ns"]) / 1e6
        _check(
            left < right
            and right - left == gaps[k - 1]
            and gaps[k - 1] >= DELAYS[k] + 450
            and after["source_ms"] == 0
            and after["cut_id"] == k
            and before["tracks"][0]["track_id"] != after["tracks"][0]["track_id"]
            and any(b == left for _, b in score["predicted"])
            and any(a == right for a, _ in score["predicted"]),
            "重连前后轨迹未分开或时间基准未重置",
        )
        boundaries.append(
            {
                "from_ms": left,
                "to_ms": right,
                "gap_ms": right - left,
                "first_source_ms": after["source_ms"],
                "first_frame_index": after["frame_index"],
                "server_silence_ms": silent,
                "delay_before_response_ms": (calls[k]["start_ns"] - calls[k]["received_ns"]) / 1e6,
                "new_track": True,
            }
        )
    missing = [(b["from_ms"], b["to_ms"]) for b in boundaries]
    filled = _overlap([(f["start_ms"], f["end_ms"]) for f in frames], missing)
    exposed = _overlap(score["predicted"], missing)
    _check(filled == exposed == 0, "将缺口误计为观察或曝光")
    return {
        **score,
        "media": media,
        "observed_ms": observed,
        "coverage_complete": summary["coverage_complete"],
        "boundaries": boundaries,
        "gap_observed_ms": filled,
        "gap_exposed_ms": exposed,
        "frames_sha256": summary["frames_sha256"],
    }


def _clipped(row, frames, rate):
    # A resumed frame proves that the cap falls inside an outage. That frame
    # is outside the requested time range and must not become an observation.
    summary, report = row["summary"], row["report"]
    media = summary["media"]
    _check(
        media["stop_reason"] == "duration_limit"
        and media["last_ms"] > GAP_LIMIT
        and media["disconnects"] == media["reconnects"] == media["retries"] == 1
        and media["decoded_frames"] == SPAN // STEP + 2
        and media["gaps"] == summary["gaps"] == 1
        and media["gap_ms"] == summary["gap_ms"] == GAP_LIMIT - SPAN
        and not summary["coverage_complete"]
        and not media["clock_estimated"]
        and report["observed_ms"] == report["board_visible_ms"] == frames[-1]["end_ms"] == SPAN
        and len(frames) == SPAN * rate // 1000
        and all(
            f["cut_id"] == 0
            and f["end_ms"] <= SPAN
            and f["start_ms"] == f["source_ms"]
            and not f["end_estimated"]
            for f in frames
        ),
        "时长上限落在断流内时须截断未观察区间",
    )
    score = _score(report, [], SPAN, rate)
    _check(all(b <= SPAN for _, b in score["predicted"]), "时长上限外仍有曝光")
    return {
        **score,
        "media": media,
        "observed_ms": SPAN,
        "limit_ms": GAP_LIMIT,
        "gap_observed_ms": 0,
        "gap_exposed_ms": 0,
    }


def _case(root, rate, case, sources):
    file, steady, split = sources
    if case == "file":
        row, frames, archive, timing = _execute(root, rate, case, file, None, {})
        calls = []
    else:
        plan = split if case == "reconnect" else steady
        if case == "gap_limit":
            plan = split[:2]
        if case == "stop":
            plan = [_paused(steady[0])]
        with _feed(plan) as (server, streams):
            row, frames, archive, timing = _execute(root, rate, case, None, server, streams)
            calls = server.calls
    result = (
        _clipped(row, frames, rate)
        if case == "gap_limit"
        else _check_timeline(row, frames, case, rate, calls)
    )
    return {
        "case": case,
        "fps": rate,
        "requests": len(calls),
        "timing": timing,
        "archive": archive,
        **result,
    }


def _paused(normal):
    return replace(normal, pause_at=len(_prefix(normal.body, 80)))


def _timeout(normal, stage):
    """Separate decoder timeout checks use short limits, never alter job defaults."""
    opening = stage == "open"
    reply = replace(normal, delay_ms=2500) if opening else _paused(normal)
    timeout = 350
    with _feed([reply]) as (server, streams):
        source = stream_source(ALIAS, streams)
        t = perf_counter_ns()
        failed = False
        with open_media(source, sample_fps=10.0, max_retries=0, timeout_ms=timeout) as reader:
            try:
                frames = list(reader)
            except FrameSourceError:
                failed = True
            stats = reader.stats
        elapsed = (perf_counter_ns() - t) / 1e6
        _check(
            elapsed >= timeout * 0.9 and failed == opening and stats.retries == 0,
            "解码超时未按预设生效",
        )
        if opening:
            _check(
                "start_ns" not in server.calls[0]
                and stats.decoded_frames == 0
                and stats.stop_reason == "error",
                "打开超时须在首字节到达前失败",
            )
        else:
            _check(
                stats.stop_reason == "disconnected"
                and stats.decoded_frames == 80
                and frames[-1].end_ms == stats.last_ms == 3950
                and not frames[-1].end_estimated,
                "读取超时后须截止在最后成功时间戳",
            )
        return {
            "timeout_ms": timeout,
            "elapsed_ms": elapsed,
            "stop_reason": stats.stop_reason,
            "decoded_frames": stats.decoded_frames,
            "last_ms": stats.last_ms,
        }


def _stats(values):
    return {
        "min": min(values),
        "median": median(values),
        "mean": mean(values),
        "p95": sorted(values)[ceil(0.95 * len(values)) - 1],
        "max": max(values),
        "sd": pstdev(values),
    }


def _summary(group):
    first = group[0]
    _check(
        all(row["metrics"] == first["metrics"] for row in group), "相同采样率的合成事件结果不一致"
    )
    return {
        "metrics": first["metrics"],
        "timing": {
            name: _stats([row["timing"][name] for row in group]) for name in first["timing"]
        },
        "gap_ms": _stats([row["media"]["gap_ms"] for row in group]),
        "observed_ms": first["observed_ms"],
        "gap_observed_ms": sum(row["gap_observed_ms"] for row in group),
        "gap_exposed_ms": sum(row["gap_exposed_ms"] for row in group),
    }


def _benchmark(root, repeats):
    import cv2
    import numpy as np

    _check(
        any("FFMPEG:" in row and "YES" in row for row in cv2.getBuildInformation().splitlines()),
        "当前 OpenCV 未提供 FFmpeg",
    )
    modes = ("continuous", "reconnect")
    sources = _sources(root)
    file, steady, split = sources
    checks = {stage: _timeout(steady[0], stage) for stage in ("open", "read")}

    def job(rate, case):
        with TemporaryDirectory(dir=root) as scratch:
            return _case(Path(scratch), rate, case, sources)

    checks["file"] = job(SOURCE_FPS, "file")
    checks["stop"] = job(10, "stop")
    checks["gap_limit"] = job(10, "gap_limit")
    for case in modes:
        job(SOURCE_FPS, case)
    runs = []
    for cycle in range(repeats):
        for rate in RATES[cycle:] + RATES[:cycle]:
            for case in modes if cycle % 2 == 0 else modes[::-1]:
                runs.append({"cycle": cycle + 1, **job(rate, case)})
    summary = {
        case: {
            str(rate): _summary([r for r in runs if r["case"] == case and r["fps"] == rate])
            for rate in RATES
        }
        for case in modes
    }
    modules = (
        "pitchside_api.football_jobs",
        "pitchside_api.football_inputs",
        "pitchside_api.football_reports",
        "pitchside_ads.football.media",
        "pitchside_ads.football.analysis",
        "pitchside_ads.football.exposure",
        "pitchside_ads.football.tracks",
        "pitchside_ads.football.plugins.media_sampler",
        "pitchside_ads.football.plugins.tracks",
        "pitchside_ads.football.export_verify",
    )
    return {
        "schema": "football-stream-timing-v1",
        "synthetic": True,
        "profile": {
            "script_sha256": hash_file(Path(__file__)),
            "modules_sha256": {
                name: hash_file(Path(sys.modules[name].__file__)) for name in modules
            },
            "transport": "loopback_http_mjpeg_avi",
            "model": "synthetic_red_patch_cpu",
            "dimensions": list(SIZE),
            "source_fps": SOURCE_FPS,
            "sample_fps": list(RATES),
            "segment_ms": SPAN,
            "labelled_ms": SEGMENTS,
            "event_iou": 0.5,
            "rules": RULES,
            "file_sha256": _sha(file),
            "continuous_sha256": _sha(steady[0].body),
            "reconnect_replies": [
                {
                    "declared_bytes": r.declared,
                    "sent_bytes": len(r.body),
                    "pause_ms": r.delay_ms,
                    "sha256": _sha(r.body),
                }
                for r in split
            ],
            "warmup_per_mode_at_source_fps": 1,
            "repeats": repeats,
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "logical_cpus": os.cpu_count(),
        },
        "checks": checks,
        "runs": runs,
        "summary": summary,
    }


def _environment(root):
    # Start a fresh CPU interpreter without inheriting endpoints, proxies,
    # credentials, OpenCV options, user-site packages or a real workspace.
    repo = Path(__file__).resolve().parents[1]
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT") if k in os.environ}
    env.update(
        PYTHONPATH=os.pathsep.join(str(repo / p) for p in ("scripts", "src", "apps/api/src")),
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        TEMP=str(root),
        TMP=str(root),
        TMPDIR=str(root),
        HOME=str(root),
        USERPROFILE=str(root),
        PITCHSIDE_HOME=str(root),
        NO_PROXY=HOST,
        no_proxy=HOST,
        OPENCV_LOG_LEVEL="SILENT",
        OPENCV_FFMPEG_LOGLEVEL="-8",
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OPENCV_FOR_THREADS_NUM="1",
    )
    return env


def _worker():
    try:
        root = Path.cwd()
        write_json(root / "result.json", _benchmark(root, int(sys.argv[1])))
    except ProbeError as exc:
        sys.stdout.write(str(exc))
        raise SystemExit(2) from None


def run_probe(*, repeats: int = 4) -> dict:
    _check(type(repeats) is int and 1 <= repeats <= 4, "测速轮次须为 1 至 4 的整数")
    base = local(Path.cwd())
    configured = os.environ.get("PITCHSIDE_HOME")
    _check(not configured or Path(configured).absolute() == base, "请在本机工作区根目录运行")
    run_id = new_run_id()
    target = local(run_dir("stream-timing", run_id))
    _check(target.is_relative_to(base) and not target.exists(), "需要本机工作区内的新运行目录")
    with TemporaryDirectory(dir=base, prefix="stream-check-") as raw:
        root = Path(raw)
        try:
            child = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from football_stream_timing import _worker; _worker()",
                    str(repeats),
                ],
                cwd=root,
                env=_environment(root),
                timeout=420,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            raise ProbeError("合成流实验超时，已中止隔离进程") from None
        if child.returncode == 2:
            raise ProbeError(child.stdout.decode("utf-8").strip())
        _check(child.returncode == 0, "隔离实验失败，请检查本机 FFmpeg、API 依赖和回环连接")
        payload = read_json(root / "result.json")
    payload["run_id"] = run_id
    with new_output(target) as stage:
        write_json(stage / "probe.json", payload)
    return payload


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "仅允许通过 --repeats 指定 1 至 4 轮，不接受地址或凭据。\n")


def main(args=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repeats", type=int, default=4, choices=range(1, 5))
    options = parser.parse_args(args)
    try:
        report = run_probe(repeats=options.repeats)
    except ProbeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except (OSError, PitchsideError, ApiError, ValueError):
        sys.stderr.write("实验未发布，请检查本机工作区或解码依赖。\n")
        return 1
    run_id = report["run_id"]
    sys.stdout.write(f"stream-timing  {run_id}\n")
    sys.stdout.write(f"probe.json  {hash_file(run_dir('stream-timing', run_id) / 'probe.json')}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""G48 本机双路合成验收。仅对临时 FootballJobs 实例投递回环视频。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingTCPServer
from statistics import mean, median, pstdev
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock, Thread
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.brand_gallery import local_path
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export_verify import digest, verify_bundle
from pitchside_api.errors import ApiError
from pitchside_api.football_inputs import local
from pitchside_api.football_jobs import FootballJobs
from pitchside_api.football_store import StoreNotFound

FPS = {"red": 10, "blue": 5}
SIZE = (96, 48)
LIMIT = 1200
SAMPLE_FPS = 10
TIMEOUT = 45
MATCH = "synthetic-dual"


class ProbeError(Exception):
    """只提示验收步骤，避免在报告中泄露服务地址和本地路径。"""


def _check(ok, message):
    if not ok:
        raise ProbeError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _clip(root, alias, count):
    import cv2
    import numpy as np

    path = root / (alias + ".avi")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS[alias], SIZE)
    try:
        _check(writer.isOpened(), "本机 OpenCV 无法生成 MJPEG AVI")
        pixels = np.empty((SIZE[1], SIZE[0], 3), dtype=np.uint8)
        for i in range(count):
            pixels[:] = (24, 32, 210) if alias == "red" else (210, 32, 24)
            x = 4 * (i % 20)
            pixels[2:8, x : x + 6] = 230
            writer.write(pixels)
    finally:
        writer.release()
    return path.read_bytes()


def _source_video(root):
    steady = {k: _clip(root, k, 2 * fps) for k, fps in FPS.items()}
    return steady, _clip(root, "red", 7)


@contextmanager
def _listener(alias, handler):
    with ThreadingTCPServer(("127.0.0.1", 0), handler) as server:
        server.channel = alias
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.025}, name="synthetic-video"
        )
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def _loopback(steady, short, case):
    """只接收已知路径，不映射磁盘、代理或重定向。每次试验独占回环临时端口。"""
    calls = dict.fromkeys(FPS, 0)
    lock = Lock()
    paths = {"/" + name + ".avi": name for name in FPS}

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(3)
            super().setup()

        def log_message(self, *args):
            pass

        def do_GET(self):
            alias = paths.get(self.path)
            if alias != self.server.channel:
                self.send_error(404)
                return
            with lock:
                calls[alias] += 1
                request = calls[alias]
            body = steady[alias]
            if alias == "red":
                if case == "disconnect":
                    body = short if request == 1 else b""
                if case == "unavailable":
                    body = b""
            self.send_response(200 if body else 503)
            self.send_header("Content-Type", "video/x-msvideo")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if body:
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.wfile.write(body)

    # 不采用操作者的直播预设、代理或 FFmpeg 自定义选项。上下文退出后还原。
    settings = {
        k: ""
        for k in (
            "HTTP_PROXY",
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        )
    }
    settings.update(NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    with patch.dict(os.environ, settings), ExitStack() as stack:
        urls = {}
        for path, alias in paths.items():
            port = stack.enter_context(_listener(alias, Handler))
            urls[alias] = f"http://127.0.0.1:{port}{path}"
        yield urls, calls


def _color(image):
    r, _, b = image.getpixel((48, 32))
    _check(abs(r - b) > 100, "视频颜色标识已损坏")
    return "red" if r > b else "blue"


def _mask(alias):
    import numpy as np

    mask = np.zeros((48, 96), dtype=bool)
    x = 4 if alias == "red" else 52
    mask[12:36, x : x + 40] = True
    return mask


class _Gate:
    """只在取消用例同步工作者。正常测速和断流场景不等待控制信号。"""

    def __init__(self, case, isolated):
        self.case, self.isolated = case, isolated
        self.held = None
        self.blocked = Event()
        self.release = Event()

    def step(self, alias, index):
        if self.case == "cancel_active" and self.isolated and alias == "blue" and index == 1:
            _check(self.blocked.wait(TIMEOUT), "未观测到目标任务运行")
        if index == 2 and (
            self.case == "cancel_waiting" or (self.case == "cancel_active" and alias == "red")
        ):
            self.held = alias
            self.blocked.set()
            _check(self.release.wait(TIMEOUT), "取消测试未按时释放工作线程")


class _Board:
    task = "segment"
    device = "cpu"

    def __init__(self, gate):
        self.gate = gate
        self.calls = 0

    def predict(self, image, size):
        _check(size == SIZE, "解码分辨率与合成素材不符")
        alias = _color(image)
        self.calls += 1
        self.gate.step(alias, self.calls)
        return _mask(alias)


class _Models:
    def __init__(self, gate):
        self.gate = gate

    def catalog(self):
        return {"board": [{"id": "synthetic"}], "logo": [], "brand": []}

    def snapshot(self, *, board, logo, brand, device):
        _check(
            board == "synthetic" and logo is None and brand is None and device == "cpu",
            "验收只允许固定的 CPU 栏面替身",
        )
        return {"board": {"id": board}, "logo": None, "brand": {"enabled": False}, "device": "cpu"}

    def load(self, snapshot):
        return SimpleNamespace(board=_Board(self.gate), logo=None, brand=None, verify=lambda: None)


class _TimedJobs(FootballJobs):
    """只在原分析任务入口和自动导出返回处记时间，不改排队、取消、恢复或持久化。"""

    def __init__(self, *args, **kwargs):
        self.spans = {}
        self.completed = Event()
        super().__init__(*args, **kwargs)

    def _analyze(self, task):
        start = perf_counter_ns()
        try:
            return super()._analyze(task)
        finally:
            self.spans[task.job_id] = (start, perf_counter_ns())
            self.completed.set()


def _idle(service):
    with service._changed:
        _check(
            service._changed.wait_for(
                lambda: not service._queue and service._active is None and not service._reserved,
                timeout=TIMEOUT,
            ),
            "队列未在限时内完成",
        )


def _submit(service, alias, barrier):
    barrier.wait(TIMEOUT)
    start = perf_counter_ns()
    row = service.submit_stream(
        alias,
        board="synthetic",
        device="cpu",
        sample_fps=SAMPLE_FPS,
        max_duration_ms=LIMIT,
        match_id=MATCH,
        match_name="合成双路",
        title="合成 " + alias,
    )
    return row["id"], start, perf_counter_ns()


class _Measure:
    """活动窗口从同时释放提交者开始，到两个队列退出活动状态为止。"""

    def __init__(self):
        self.stop = Event()
        self.rss = []
        self.process = self.thread = None
        try:
            import psutil
        except ImportError:
            return
        self.sampling_errors = (OSError, psutil.Error)
        with suppress(*self.sampling_errors):
            self.process = psutil.Process()

    def sample(self):
        if self.process is None:
            return
        try:
            self.rss.append(self.process.memory_info().rss)
        except self.sampling_errors:
            self.process = None

    def _watch(self):
        while not self.stop.wait(0.025):
            self.sample()

    def start(self):
        self.sample()
        self.t0 = perf_counter_ns()
        self.cpu0 = process_time_ns()
        if self.process is not None:
            self.thread = Thread(target=self._watch, name="dual-memory")
            self.thread.start()

    def finish(self):
        cpu = (process_time_ns() - self.cpu0) / 1e9
        wall = (perf_counter_ns() - self.t0) / 1e9
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.sample()
        return {
            "wall_s": wall,
            "process_cpu_s": cpu,
            "mean_cpu_cores": cpu / wall,
            "rss_sample_count": len(self.rss),
            "sampled_peak_rss_bytes": max(self.rss, default=None),
        }


def _gather(services, gate):
    result = {}
    meter = _Measure()
    cancel = None
    # 三方同时起跑，提交线程创建和合成视频编码不进入吞吐量。
    sync = Barrier(3, action=meter.start)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submits = {k: pool.submit(_submit, v, k, sync) for k, v in services.items()}
        sync.wait(TIMEOUT)
        try:
            result = {k: v.result(timeout=TIMEOUT) for k, v in submits.items()}
            if gate.case.startswith("cancel"):
                _check(gate.blocked.wait(TIMEOUT), "没有观测到可取消任务")
                alias = gate.held
                other = next(k for k in FPS if k != alias)
                waiting = gate.case == "cancel_waiting"
                cancel = other if waiting else alias
                if gate.isolated:
                    _check(
                        services[other].completed.wait(TIMEOUT)
                        and services[other].get(result[other][0], detail=True)["export_status"]
                        == "ready",
                        "另一路被阻塞，未独立完成归档",
                    )
                active = services[alias].get(result[alias][0])
                _check(
                    active["status"] == "running" and active["processed_frames"] >= 1,
                    "目标任务没有产生进度",
                )
                service = services[cancel]
                target = result[cancel][0]
                if waiting:
                    _check(service.get(target)["status"] == "queued", "第二路未进入等待状态")
                _check(service.cancel(target)["status"] == "cancelled", "取消未生效")
                gate.release.set()
            for service in set(services.values()):
                _idle(service)
        finally:
            gate.release.set()
            resources = meter.finish()
    spans = {k: services[k].spans.get(job) for k, (job, *_) in result.items()}
    active = [v for v in spans.values() if v]
    overlap = (
        max(0, min(end for _, end in active) - max(start for start, _ in active))
        if len(active) > 1
        else 0
    )
    _check(gate.isolated or not overlap, "单工作者出现分析窗口重叠")
    _check(not gate.isolated or gate.case != "cancel_active" or overlap > 0, "活动任务未并发")
    resources.update(peak_active=2 if overlap else int(bool(active)), overlap_ms=overlap / 1e6)
    timing = {}
    for k, (job, sent, returned) in result.items():
        span = spans[k]
        timing[k] = {
            "job_id": job,
            "submit_ms": (sent - meter.t0) / 1e6,
            "submit_call_ms": (returned - sent) / 1e6,
            "submit_to_analysis_ms": (span[0] - sent) / 1e6 if span else None,
            "waiting_after_submit_ms": max(0, span[0] - returned) / 1e6 if span else None,
            "analysis_ms": (span[1] - span[0]) / 1e6 if span else None,
            "finished_ms": (span[1] - meter.t0) / 1e6 if span else None,
        }
    return timing, resources, cancel


def _verified_archive(service, row):
    _check(
        row["export_status"] == "ready" and len(row["exports"]) == 1,
        "每份完成的任务须有一个自动归档",
    )
    entry = row["exports"][0]
    archive = service.archive(row["id"], entry["archive"])
    folder = archive.with_suffix("")
    _check(hash_file(archive) == entry["archive_sha256"] == entry["sha256"], "压缩包摘要不一致")
    verify_bundle(folder, manifest_sha256=entry["manifest_sha256"])
    actual = {
        p.relative_to(folder).as_posix(): hash_file(p) for p in folder.rglob("*") if p.is_file()
    }
    with ZipFile(archive) as zipped:
        _check(
            len(zipped.namelist()) == len(actual)
            and set(zipped.namelist()) == actual.keys()
            and all(_sha(zipped.read(name)) == value for name, value in actual.items()),
            "压缩包与核验目录中的文件不一致",
        )
        facts = json.loads(zipped.read("facts.json"))
    _check(
        facts["job"]["id"] == facts["job"]["video_id"] == row["id"]
        and facts["job"]["match_id"] == MATCH
        and facts["report"] == row["report"]
        and facts["summary"]["frames_sha256"] == row["summary"]["frames_sha256"],
        "归档与任务的比赛、播出、结果或帧摘要不一致",
    )
    return folder, facts, archive.stat().st_size


def _observe(service, alias, row, short):
    import numpy as np

    summary = row["summary"]
    media = summary["media"]
    step = 1000 // FPS[alias]
    end = 600 if short else LIMIT
    expected = list(range(0, end, step))
    _check(
        media["kind"] == "stream"
        and media["time_base"] in ("opencv_pos_msec", "pts")
        and not media["clock_estimated"]
        and media["stop_reason"] == ("disconnected" if short else "duration_limit")
        and media["retries"] == (2 if short else 0)
        and media["reconnects"] == 0
        and media["disconnects"] == int(short)
        and media["decoded_frames"] == len(expected) + 1,
        "断流重试、解码数量或时间基准不符",
    )
    _check(
        row["processed_ms"]
        == row["report"]["observed_ms"]
        == row["report"]["board_visible_ms"]
        == end
        and row["processed_frames"] == media["sampled_frames"] == len(expected)
        and not summary["coverage_complete"]
        and summary["evidence_complete"]
        and summary["source_sha256"] is None
        and not row["report"]["brands"]
        and summary["runtime_devices"]["board"] == "cpu",
        "直播时长、CPU 设备或证据范围不符",
    )
    folder, facts, size = _verified_archive(service, row)
    frames = service.frames(row["id"])["items"]
    _check(
        frames == facts["frames"] and digest(frames) == summary["frames_sha256"],
        "帧索引与归档不一致",
    )
    marker = _mask(alias)
    for i, (frame, start) in enumerate(zip(frames, expected, strict=True)):
        _check(
            frame["frame_index"] == i
            and frame["source_ms"] == frame["start_ms"] == start
            and frame["end_ms"] == start + step
            and not frame["end_estimated"]
            and not frame["gap_before_ms"]
            and frame["board_pixels"] == int(marker.sum()),
            "源时间戳、采样窗口或掩膜面积不符",
        )
        with (
            Image.open(folder / frame["original"]) as image,
            Image.open(folder / frame["mask"]) as mask,
        ):
            _check(
                _color(image) == alias and np.array_equal(np.asarray(mask) > 0, marker),
                "原画或栏面证据混入其他播出",
            )
    for kind in ("original", "overlay", "mask"):
        actual = service.evidence(row["id"], 0, kind)
        _check(hash_file(actual) == frames[0][kind + "_sha256"], "通过证据接口取得的图像与归档不符")
    receipt = row["exports"][0]
    return {
        "observed_ms": end,
        "observations": len(expected),
        "media": media,
        "source_ms": [f["source_ms"] for f in frames],
        "frame_sha256": summary["frames_sha256"],
        "first_image_sha256": frames[0]["original_sha256"],
        "first_mask_sha256": frames[0]["mask_sha256"],
        "manifest_sha256": receipt["manifest_sha256"],
        "archive_sha256": receipt["archive_sha256"],
        "evidence_bytes": summary["evidence_bytes"],
        "archive_bytes": size,
    }


def _verify(services, timing, calls, gate, cancel):
    records = {}
    published = {}
    for alias, service in services.items():
        job = timing[alias]["job_id"]
        row = service.get(job, detail=True)
        status = "finished"
        if alias == cancel:
            status = "cancelled"
        elif alias == "red" and gate.case == "unavailable":
            status = "failed"
        _check(
            row["status"] == status
            and row["id"] == row["video_id"] == job
            and row["match_id"] == MATCH
            and row["source_kind"] == "stream"
            and row["config"]["source"] == {"stream_id": alias},
            f"{gate.case} 场景的 {alias} 状态或来源不符，应为 {status}，实际为 {row['status']}",
        )
        details = {"status": status, "requests": calls[alias], **timing[alias]}
        if status == "finished":
            observed = _observe(service, alias, row, gate.case == "disconnect" and alias == "red")
            details.update(observed)
            published[alias] = row["exports"][0]["archive"]
        else:
            _check(
                row["report"] is None
                and not row["exports"]
                and not row["observations"]
                and row["export_status"] == "none"
                and not any((service.root / "jobs" / job).iterdir()),
                "失败或取消的任务发布了未完成的观察、报告或证据",
            )
            if gate.case == "cancel_waiting":
                _check(calls[alias] == 0 and job not in service.spans, "等待中取消仍触发取流")
        records[alias] = details
    _check(records["red"]["job_id"] != records["blue"]["job_id"], "复用了另一份播出编号")
    if len(published) == 2:
        for field in ("archive_sha256", "first_image_sha256", "first_mask_sha256", "frame_sha256"):
            _check(records["red"][field] != records["blue"][field], "两路本应不同的证据出现重复")
        for alias, other in (("red", "blue"), ("blue", "red")):
            try:
                services[alias].archive(records[alias]["job_id"], published[other])
            except StoreNotFound:
                pass
            else:
                raise ProbeError("归档可由不相干的播出编号访问")
    return records


def _case(root, steady, short, case, isolated):
    gate = _Gate(case, isolated)
    with _loopback(steady, short, case) as (urls, calls), ExitStack() as stack:
        services = {}
        for key in FPS if isolated else ("shared",):
            mapping = {key: urls[key]} if isolated else urls
            service = _TimedJobs(root / key, models=_Models(gate), streams=mapping)
            stack.callback(service.close)
            for alias in mapping:
                services[alias] = service
        stack.callback(gate.release.set)
        limits = services["red"].catalog()["limits"]
        timing, resources, cancel = _gather(services, gate)
        records = _verify(services, timing, calls, gate, cancel)
        if isolated:
            for key, other in (("red", "blue"), ("blue", "red")):
                try:
                    services[key].get(records[other]["job_id"])
                except StoreNotFound:
                    pass
                else:
                    raise ProbeError("独立资料库读到了其他队列的播出")
    paths = [p for p in root.rglob("*") if p.is_file()]
    _check(all(b"127.0.0.1" not in p.read_bytes() for p in paths), "回环地址出现在持久化文件中")
    resources.update(
        workers=len(set(services.values())),
        max_pending_per_queue=limits["max_pending"],
        max_evidence_bytes_per_job=limits["max_evidence_bytes"],
        persisted_bytes=sum(p.stat().st_size for p in paths),
        evidence_bytes=sum(r.get("evidence_bytes", 0) for r in records.values()),
        archive_bytes=sum(r.get("archive_bytes", 0) for r in records.values()),
    )
    if case == "healthy":
        resources["samples_per_second"] = (
            sum(r["observations"] for r in records.values()) / resources["wall_s"]
        )
    return {"case": case, "cancelled": cancel, "streams": records, "resources": resources}


def _aggregate(runs):
    result = {}
    for field in ("wall_s", "process_cpu_s", "mean_cpu_cores", "overlap_ms", "samples_per_second"):
        values = [r["resources"][field] for r in runs]
        result[field] = {
            "min": min(values),
            "median": median(values),
            "max": max(values),
            "mean": mean(values),
            "population_stddev": pstdev(values),
        }
    return result


def run_probe(target: Path, *, include_isolated: bool = False, repeats: int = 1) -> dict:
    """固定双路、合成时长和有限轮次。只发布汇总 JSON，不保留任何临时服务和素材。"""
    import cv2

    _check(
        type(include_isolated) is bool and type(repeats) is int and 1 <= repeats <= 5,
        "请选择是否测独立队列并设置 1 至 5 次正常测速",
    )
    destination = local(local_path(str(target)))
    _check(not destination.exists(), "请指定新的本机结果目录")
    destination.parent.mkdir(parents=True, exist_ok=True)
    modes = {}
    with TemporaryDirectory(dir=destination.parent, prefix="dual-") as raw:
        root = Path(raw)
        steady, short = _source_video(root)
        names = ["shared", "isolated"] if include_isolated else ["shared"]
        for name in names:
            _case(root / name / "warmup", steady, short, "healthy", name == "isolated")
            modes[name] = {"normal": []}
        order = []
        for i in range(repeats):
            turn = names if i % 2 == 0 else names[::-1]
            order.append(turn.copy())
            for name in turn:
                normal = _case(root / name / str(i), steady, short, "healthy", name == "isolated")
                modes[name]["normal"].append(normal)
        for name in names:
            isolated = name == "isolated"
            scenarios = ["disconnect", "unavailable", "cancel_active"]
            if not isolated:
                scenarios.append("cancel_waiting")
            modes[name]["summary"] = _aggregate(modes[name]["normal"])
            modes[name]["checks"] = {
                case: _case(root / name / case, steady, short, case, isolated) for case in scenarios
            }
        payload = {
            "schema": "football-multistream-probe-v1",
            "synthetic": True,
            "model": "fixed_mask_cpu",
            "transport": "loopback_http_mjpeg_avi",
            "profile": {
                "match_id": MATCH,
                "script_sha256": hash_file(Path(__file__)),
                "normal_order": order,
                "dimensions": list(SIZE),
                "fps": FPS,
                "input_sha256": {k: _sha(v) for k, v in steady.items()},
                "short_input_sha256": _sha(short),
                "sample_fps": SAMPLE_FPS,
                "duration_limit_ms": LIMIT,
                "batch": 1,
                "warmup_runs_per_mode": 1,
                "normal_runs_per_mode": repeats,
                "logical_cpus": os.cpu_count(),
                "opencv": cv2.__version__,
                "python": sys.version.split()[0],
                "platform": sys.platform,
                "rss_poll_ms": 25,
            },
            "modes": modes,
        }
    with new_output(destination) as stage:
        write_json(stage / "probe.json", payload)
    return payload


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="全新本机结果目录")
    parser.add_argument(
        "--include-isolated", action="store_true", help="另测每路独立资料根和 CPU 队列"
    )
    parser.add_argument(
        "--repeats", type=int, default=1, choices=range(1, 6), help="每种模式的正常测速轮次"
    )
    options = parser.parse_args(args)
    try:
        report = run_probe(**vars(options))
    except ProbeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except ImportError:
        sys.stderr.write("请安装现有 API、NumPy 与具备 FFmpeg 的 OpenCV。\n")
        return 1
    except (OSError, ValueError, ApiError, PitchsideError):
        sys.stderr.write("双路合成验收未完成，请核对本机临时目录、解码器及回环连接。\n")
        return 1
    for mode, record in report["modes"].items():
        summary = record["summary"]
        speed = summary["samples_per_second"]["median"]
        overlap = summary["overlap_ms"]["median"]
        sys.stdout.write(
            f"{mode}  合成采样吞吐中位数 {speed:.2f} 帧/秒，分析窗口重叠中位数 {overlap:.2f} ms\n"
        )
    sys.stdout.write(f"probe.json  {hash_file(options.target / 'probe.json')}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

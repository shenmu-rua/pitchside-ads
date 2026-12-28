"""现有单模型测速的可选进程资源记录。只在明确执行测量时读取本机传感器。"""

from __future__ import annotations

import math
import os
import platform
import re
import statistics
import threading
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl, read_yaml, write_json, write_jsonl
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of, hash_file
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE, start_run

STAGE = "football-profile"
SCHEMA = "football-bench-profile-v1"
SAMPLES = "resources.jsonl"
_FIELDS = ("rss_bytes", "cpu_temp_c", "cuda_allocated_bytes", "gpu_temp_c")


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _optional(read):
    # 仅包裹单个可选传感器。平台不支持或没有读取权限时保留缺值。
    try:
        return read()
    except Exception:
        return None


def _cpu_name():
    name = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor()
    if not name and platform.system() == "Linux":
        info = _optional(lambda: Path("/proc/cpuinfo").read_text(encoding="utf-8")) or ""
        for line in info.splitlines():
            key, _, value = line.partition(":")
            if key.strip().lower() in {"model name", "hardware"} and value.strip():
                return value.strip()
    return name.strip() if name and name.strip() else None


def hardware(device: str) -> dict:
    """主机名与 CUDA UUID 只保留内容指纹。CPU 不调用 CUDA。"""
    import torch

    host = platform.node().strip().lower()
    cpu = _cpu_name()
    record = {
        "host_fp": fingerprint_of(["football-host-v1", host]) if host else None,
        "cpu": cpu,
        "machine": platform.machine() or None,
        "logical_cpus": os.cpu_count(),
        "device": device,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    if device.startswith("cuda:"):
        props = torch.cuda.get_device_properties(device)
        uuid = str(getattr(props, "uuid", "")).strip().lower()
        if not uuid.removeprefix("gpu-").replace("-", "").strip("0") or uuid in {"none", "unknown"}:
            uuid = None
        record.update(
            gpu=props.name,
            gpu_uuid_fp=fingerprint_of(["football-gpu-v1", str(uuid)]) if uuid else None,
            gpu_bytes=props.total_memory,
            cuda=torch.version.cuda,
            matmul_tf32=_optional(lambda: torch.backends.cuda.matmul.allow_tf32),
            cudnn_tf32=_optional(lambda: torch.backends.cudnn.allow_tf32),
        )
    return record


def _sensor(device: str):
    try:
        import psutil
    except ImportError:
        psutil = None
    process = _optional(psutil.Process) if psutil is not None else None
    gpu = None
    if device.startswith("cuda:"):
        import torch

        gpu = torch.cuda

    def temperature():
        # 不把 ACPI 主板、硬盘或显卡温度标成 CPU 温度。
        sources = {"coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal"}
        values = [
            float(sensor.current)
            for name, sensors in psutil.sensors_temperatures().items()
            if name.lower() in sources
            for sensor in sensors
            if sensor.current is not None and math.isfinite(sensor.current)
        ]
        return max(values, default=None)

    def read():
        return {
            "rss_bytes": _optional(lambda: process.memory_info().rss) if process else None,
            "cpu_temp_c": _optional(temperature) if psutil else None,
            "cuda_allocated_bytes": _optional(lambda: gpu.memory_allocated(device))
            if gpu
            else None,
            "gpu_temp_c": _optional(lambda: gpu.temperature(device)) if gpu else None,
        }

    return read, getattr(psutil, "__version__", None)


def _interval_cpu(previous, current):
    if previous is None:
        return None
    elapsed = current["at_ns"] - previous["at_ns"]
    _require(elapsed > 0, "相邻采样时刻必须递增")
    return 100 * (current["cpu_ns"] - previous["cpu_ns"]) / elapsed


def observe(call: Callable[[], dict], *, device: str, sample_ms: int):
    """窗口包住原 benchmark_football 调用。采样线程不写磁盘，停止后才汇总。"""
    _require(
        type(sample_ms) is int and 0 <= sample_ms <= threading.TIMEOUT_MAX * 1000,
        "采样间隔超出可用毫秒范围",
    )
    before = hardware(device)
    read, psutil_version = _sensor(device) if sample_ms else (None, None)
    rows = []
    errors = []
    stop = threading.Event()
    period = sample_ms * 1_000_000

    def watch():
        try:
            deadline = start
            while not stop.is_set():
                begin = time.perf_counter_ns()
                cpu_ns = time.process_time_ns() - cpu
                values = read()
                end = time.perf_counter_ns()
                rows.append(
                    {"at_ns": begin - start, "cost_ns": end - begin, "cpu_ns": cpu_ns, **values}
                )
                # 读取慢于采样周期时跳过已错过的时刻，避免挤占后续测量。
                deadline += period * (1 + max(0, end - deadline) // period)
                stop.wait((deadline - end) / 1e9)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=watch, name="football-resources") if sample_ms else None
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    if worker:
        worker.start()
    try:
        begin = time.perf_counter_ns()
        result = call()
        end = time.perf_counter_ns()
    finally:
        stop.set()
        if worker:
            worker.join()
    if errors:
        raise ConfigError("资源采样线程异常，无法发布采样报告") from errors[0]
    process = time.process_time_ns() - cpu
    duration = time.perf_counter_ns() - start
    after = hardware(device)
    for index, row in enumerate(rows):
        row["process_cpu_pct_one_core"] = _interval_cpu(rows[index - 1] if index else None, row)
    runtime = {
        "hardware_before": before,
        "hardware_after": after,
        "sample_ms": sample_ms,
        "psutil": psutil_version,
        "duration_ns": duration,
        "call_ns": end - begin,
        "cpu_ns": process,
    }
    return result, runtime, rows


def _validate_hardware(data: dict, bench: dict) -> None:
    base = {
        "host_fp",
        "cpu",
        "machine",
        "logical_cpus",
        "device",
        "torch",
        "threads",
        "interop_threads",
    }
    gpu = bench["device"].startswith("cuda:")
    if gpu:
        base.update(("gpu", "gpu_uuid_fp", "gpu_bytes", "cuda", "matmul_tf32", "cudnn_tf32"))
        _require(all(data[k] == bench[k] for k in ("gpu", "torch", "cuda")), "GPU 记录与测速不符")
        _require(type(data["gpu_bytes"]) is int and data["gpu_bytes"] > 0, "GPU 容量无效")
        for key in ("matmul_tf32", "cudnn_tf32"):
            _require(data[key] is None or type(data[key]) is bool, "TF32 标记无效")
    _require(set(data) == base and data["device"] == bench["device"], "设备字段或逻辑设备不符")
    for key in ("host_fp", "gpu_uuid_fp"):
        value = data.get(key)
        if value is not None:
            _require(
                isinstance(value, str) and re.fullmatch(r"fp1:sha256:[0-9a-f]{64}", value),
                "硬件指纹格式无效",
            )
    for key in ("cpu", "machine", "torch"):
        value = data[key]
        _require(value is None or (isinstance(value, str) and value.strip()), "硬件名称无效")
    for key in ("threads", "interop_threads", "logical_cpus"):
        _require(data[key] is None or (type(data[key]) is int and data[key] > 0), "线程数无效")


def statistics_for(bench: dict, runtime: dict, rows: list[dict]) -> dict:
    """只从保存的相对时钟、进程 CPU 时间和原始采样重算。无法测得的量始终为空。"""
    _require(
        set(runtime)
        == {
            "hardware_before",
            "hardware_after",
            "sample_ms",
            "psutil",
            "duration_ns",
            "call_ns",
            "cpu_ns",
        },
        "资源窗口字段不符",
    )
    for name in ("hardware_before", "hardware_after"):
        _validate_hardware(runtime[name], bench)
    before, after = runtime["hardware_before"], runtime["hardware_after"]
    for name in ("host_fp", "device", "cpu", "machine", "logical_cpus", "gpu_uuid_fp", "gpu_bytes"):
        _require(before.get(name) == after.get(name), f"测量期间硬件改变：{name}")
    _require(
        all(
            type(runtime[k]) is int and runtime[k] >= 0
            for k in ("duration_ns", "call_ns", "cpu_ns", "sample_ms")
        )
        and 0 < runtime["call_ns"] <= runtime["duration_ns"]
        and runtime["sample_ms"] <= threading.TIMEOUT_MAX * 1000
        and (runtime["psutil"] is None or isinstance(runtime["psutil"], str))
        and (runtime["sample_ms"] > 0 or (not rows and runtime["psutil"] is None)),
        "采样开关、时间或间隔无效",
    )
    _require(
        bench["mean_s"] * bench["repeat"] * 1e9 <= runtime["call_ns"] + 1, "逐图计时超出调用窗口"
    )
    last_end, last_cpu = 0, 0
    for index, row in enumerate(rows):
        _require(
            set(row) == {"at_ns", "cost_ns", "cpu_ns", "process_cpu_pct_one_core", *_FIELDS},
            "资源采样字段不符",
        )
        _require(
            all(type(row[k]) is int and row[k] >= 0 for k in ("at_ns", "cost_ns", "cpu_ns"))
            and last_end <= row["at_ns"]
            and row["at_ns"] + row["cost_ns"] <= runtime["duration_ns"]
            and last_cpu <= row["cpu_ns"] <= runtime["cpu_ns"],
            "资源采样时钟无效",
        )
        interval_cpu = _interval_cpu(rows[index - 1] if index else None, row)
        _require(
            canonical_json(interval_cpu) == canonical_json(row["process_cpu_pct_one_core"]),
            "采样区间 CPU 占用与时间差不符",
        )
        last_end, last_cpu = row["at_ns"] + row["cost_ns"], row["cpu_ns"]
        for key in ("rss_bytes", "cuda_allocated_bytes"):
            _require(row[key] is None or (type(row[key]) is int and row[key] >= 0), "内存计数无效")
        for key in ("cpu_temp_c", "gpu_temp_c"):
            value = row[key]
            _require(
                value is None or (type(value) in (int, float) and math.isfinite(value)), "温度无效"
            )
        if bench["device"] == "cpu":
            _require(row["cuda_allocated_bytes"] is row["gpu_temp_c"] is None, "CPU 不应有显卡采样")
        if runtime["psutil"] is None:
            _require(row["rss_bytes"] is row["cpu_temp_c"] is None, "缺少进程采样后端")
    steps = [b["at_ns"] - a["at_ns"] for a, b in pairwise(rows)]
    cost = sum(r["cost_ns"] for r in rows)
    return {
        "samples": len(rows),
        "interval_ms": {
            "min": min(steps) / 1e6 if steps else None,
            "median": statistics.median(steps) / 1e6 if steps else None,
            "max": max(steps) / 1e6 if steps else None,
        },
        "process_cpu_pct_one_core": 100 * runtime["cpu_ns"] / runtime["duration_ns"],
        "sensor_read_ms": cost / 1e6 if rows else None,
        "sensor_read_pct_window": 100 * cost / runtime["duration_ns"] if rows else None,
        "readings": {k: sum(r[k] is not None for r in rows) for k in _FIELDS},
        "sampled_max": {
            k: max((r[k] for r in rows if r[k] is not None), default=None) for k in _FIELDS
        },
    }


def _inputs(bench: dict, source: Path) -> dict:
    return {
        "benchmark": bench["ref"],
        "model": bench["model"],
        "validation": bench["calibration"],
        "dataset": bench["dataset"],
        "weights_sha256": bench["weights_sha256"],
        "benchmark_run_sha256": hash_file(source / RUN_FILE),
        "benchmark_metrics_sha256": bench["metrics_sha256"],
        "calibration_sha256": bench["calibration_sha256"],
        "latency_sha256": bench["latency_sha256"],
    }


def _config(inputs: dict, runtime: dict) -> dict:
    return {
        "schema": SCHEMA,
        "window": "benchmark_call_with_sampler_start_and_join",
        **inputs,
        "sample_ms": runtime["sample_ms"],
    }


def save(bench, source, runtime, rows):
    """原测速已结束并通过复核。另建资源运行，不向原测速目录追加文件。"""
    stats = statistics_for(bench, runtime, rows)
    inputs = _inputs(bench, source)
    config = _config(inputs, runtime)
    with start_run(STAGE, dataset=bench["ref"].split("/")[0], config=config) as run:
        for name, value in inputs.items():
            run.add_input(name, value)
        data = run.path(SAMPLES)
        write_jsonl(data, rows)
        report = {
            **config,
            "ref": run.ref,
            "runtime": runtime,
            "stats": stats,
            "samples_sha256": hash_file(data),
        }
        metric = run.path("metrics.json")
        write_json(metric, report)
        run.summary.update(**stats, metrics_sha256=hash_file(metric))
        return report


def verify_profile(bench: dict, source: Path, folder: Path, meta: dict) -> dict:
    """仅回读关联原始运行和采样，拒绝跨测速拼接及末行残片。"""
    inputs = _inputs(bench, source)
    metric = folder / "metrics.json"
    data = folder / SAMPLES
    report = read_json(metric)
    rows = read_jsonl(data)
    with data.open("rb") as stream:
        _require(sum(1 for _ in stream) == len(rows), "资源采样行数不符")
    runtime = report["runtime"]
    stats = statistics_for(bench, runtime, rows)
    config = _config(inputs, runtime)
    digest = hash_file(metric)
    expected = {
        **config,
        "ref": meta["ref"],
        "runtime": runtime,
        "stats": stats,
        "samples_sha256": hash_file(data),
    }
    for actual, wanted in (
        (meta["inputs"], inputs),
        (read_yaml(folder / CONFIG_FILE), config),
        (report, expected),
        (meta["summary"], {**stats, "metrics_sha256": digest}),
    ):
        _require(canonical_json(actual) == canonical_json(wanted), "资源来源、配置或统计与归档不符")
    return {**report, "metrics_sha256": digest}

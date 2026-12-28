"""已校准模型的验证集单帧推理耗时。计时后再比对输出，绝不访问测试样本做推理。"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json, write_jsonl
from pitchside_ads.common.fingerprint import (
    canonical_json,
    fingerprint_folder,
    fingerprint_of,
    hash_file,
)
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.perf import latency_summary
from pitchside_ads.common.run import RUN_FILE, start_run
from pitchside_ads.eval.gate import EvalTarget
from pitchside_ads.football.inference import CalibratedPredictor, validation_source


def _validation_files(folder, val, items, task):
    """只复核本次验证图和校准归档，在预热前与全部计时后分别调用。"""
    meta = read_json(folder / RUN_FILE)
    metric = folder / "metrics.json"
    sha = hash_file(metric)
    if (
        meta.get("ref") != val["ref"]
        or meta.get("status") != "succeeded"
        or meta.get("summary", {}).get("part") != "val"
        or meta.get("summary", {}).get("metrics_sha256") != sha
        or canonical_json(read_json(metric)) != canonical_json(val)
    ):
        raise ConfigError("校准指标与已核对的验证记录不一致")
    files = {
        "calibration_sha256": sha,
        "predictions_sha256": hash_file(folder / "predictions.jsonl"),
        "input_images_fp": fingerprint_of([[name, hash_file(path)] for name, path, _ in items]),
    }
    if task == "segment":
        files["masks_fp"] = fingerprint_folder(folder / "masks")
    # 首次分割校准的指标缺少逐帧摘要。仍记录当前快照并核对测速前后是否一致。
    for key in ("predictions_sha256", "masks_fp"):
        if key in val and val[key] != files.get(key):
            raise ConfigError("逐帧验证参考与校准摘要不一致")
    return files


def _references(target: EvalTarget, folder: Path, threshold: float):
    """掩膜按位压缩留在内存中。标志保留冻结阈值以上的所有四角点。"""
    import numpy as np

    if target.model.card.task == "segment":
        result = []
        for sample in target.samples:
            with Image.open(folder / "masks" / sample.id) as im:
                if im.size != (sample.width, sample.height) or im.mode != "L":
                    raise ConfigError("归档掩膜尺寸或格式错误")
                result.append(np.packbits(np.asarray(im) > 0))
        return result
    rows = read_jsonl(folder / "predictions.jsonl")
    if [row["image"] for row in rows] != [sample.id for sample in target.samples]:
        raise ConfigError("验证预测与裁剪列表不一致")
    return [
        [
            {"quad": d["quad"], "score": d["score"]}
            for d in row["detections"]
            if d["score"] >= threshold
        ]
        for row in rows
    ]


def _matches(task, observed, reference):
    import numpy as np

    if task == "segment":
        return bool(np.array_equal(np.packbits(observed), reference))
    if len(observed) != len(reference):
        return False
    return all(
        abs(a["score"] - b["score"]) <= 1e-5
        and np.allclose(a["quad"], b["quad"], atol=1e-3, rtol=0)
        for a, b in zip(observed, reference, strict=True)
    )


def _prepare(device: str):
    """返回同步、清峰值、取峰值三个操作。CPU 不导入 CUDA。"""
    if device == "cpu":
        return {"device": "cpu"}, lambda: None, lambda: None, lambda: None
    if not device.startswith("cuda:") or not device[5:].isdecimal():
        raise ConfigError("测速只支持明确的 CPU 或 CUDA 设备")
    import torch

    gpu = torch.device(device)
    hardware = {
        "device": device,
        "gpu": torch.cuda.get_device_name(gpu),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    return (
        hardware,
        lambda: torch.cuda.synchronize(gpu),
        lambda: torch.cuda.reset_peak_memory_stats(gpu),
        lambda: torch.cuda.max_memory_allocated(gpu),
    )


def _measure(runner, items, expected, device, warmup, passes):
    hardware, sync, reset, peak = _prepare(device)
    for n in range(warmup):
        runner.predict(*items[n % len(items)][1:])
    sync()
    if runner.device != device:
        raise ConfigError("实际设备与校准时不一致")
    reset()
    rows = []
    for cycle in range(1, passes + 1):
        for (name, path, size), reference in zip(items, expected, strict=True):
            sync()
            start = time.perf_counter_ns()
            output = runner.predict(path, size)
            sync()
            elapsed = time.perf_counter_ns() - start
            if runner.device != device or elapsed <= 0:
                raise ConfigError("设备变更或耗时无效")
            rows.append(
                {
                    "pass": cycle,
                    "image": name,
                    "latency_ns": elapsed,
                    "reproduced": _matches(runner.task, output, reference),
                }
            )
            del output
    return rows, hardware, peak()


def benchmark_football(model: str, calibration: str, *, warmup: int = 15, passes: int = 3) -> dict:
    """按验证集固定顺序执行完整轮次。每次仅一张图，推理结果回到 CPU。"""
    if type(warmup) is not int or warmup < 1 or type(passes) is not int or passes < 1:
        raise ConfigError("须指定正整数预热次数与完整遍历次数")
    target, val = validation_source(model, calibration)
    if target.part != "val" or not target.samples:
        raise ConfigError("测速必须使用非空验证集")
    items = [(s.id, target.images / s.id, (s.width, s.height)) for s in target.samples]
    ref = val["ref"]
    folder = runs_dir() / ref
    files = _validation_files(folder, val, items, target.model.card.task)
    expected = _references(target, folder, val["threshold"])
    runner = CalibratedPredictor(target.model, val)
    config = {
        "model": val["model"],
        "calibration": ref,
        "weights_sha256": val["weights_sha256"],
        **files,
        "dataset": val["dataset"],
        "split_fp": val["split_fp"],
        "part": "val",
        "task": runner.task,
        "batch": 1,
        "threshold": runner.threshold,
        "params": runner.params,
        "half": False,
        "images": len(items),
        "image_order_fp": fingerprint_of([item[0] for item in items]),
        "warmup": warmup,
        "passes": passes,
        "elapsed": "path_to_cpu_geometry",
        "cuda_synchronize": val["device"].startswith("cuda:"),
        "agreement": "exact_mask" if runner.task == "segment" else "sorted_quads_1e-3px_score_1e-5",
    }
    with start_run("football-bench", dataset=target.version.dataset, config=config) as run:
        for key in ("model", "calibration", "weights_sha256", "dataset", "split_fp"):
            run.add_input(key, config[key])
        rows, hardware, peak = _measure(runner, items, expected, val["device"], warmup, passes)
        if (
            hash_file(target.model.weights) != config["weights_sha256"]
            or _validation_files(folder, val, items, runner.task) != files
        ):
            raise ConfigError("测速过程中权重、验证图或校准记录发生变化")
        raw = run.path("latency.jsonl")
        write_jsonl(raw, rows)
        stats = latency_summary([r["latency_ns"] / 1e9 for r in rows])
        mismatches = sum(not r["reproduced"] for r in rows)
        stats.update(
            serial_fps=1 / stats["mean_s"], peak_allocated_bytes=peak, mismatches=mismatches
        )
        report = {
            **config,
            **hardware,
            **stats,
            "ref": run.ref,
            "weights_bytes": target.model.weights.stat().st_size,
            "latency_sha256": hash_file(raw),
        }
        result = run.path("metrics.json")
        write_json(result, report)
        run.summary.update(**stats, metrics_sha256=hash_file(result))
        if mismatches:
            raise ConfigError(f"有 {mismatches} 次输出与验证档案不一致，请查 latency.jsonl")
        return report

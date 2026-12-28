"""只读复核专项测速的验证输入、每次计时与汇总。不会加载模型执行预测。"""

from __future__ import annotations

import click
from verify_football_eval import _check, _run, _same

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, read_yaml
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.perf import latency_summary
from pitchside_ads.common.run import CONFIG_FILE
from pitchside_ads.eval import football_holdout
from pitchside_ads.football import bench
from pitchside_ads.football.inference import _settings, validation_source


def _stats(rows, names, passes, peak):
    _check(len(rows) == passes * len(names) and len(names) > 0, "计时条数不符")
    times = []
    for i, row in enumerate(rows):
        ns = row["latency_ns"]
        _check(type(ns) is int and ns > 0, "耗时须为正整数纳秒")
        _same(
            row,
            {
                "pass": 1 + i // len(names),
                "image": names[i % len(names)],
                "latency_ns": ns,
                "reproduced": True,
            },
            "计时顺序或预测一致性",
        )
        times.append(ns / 1e9)
    stats = latency_summary(times)
    return {
        **stats,
        "serial_fps": 1 / stats["mean_s"],
        "peak_allocated_bytes": peak,
        "mismatches": 0,
    }


def verify(ref: str, *, formal: bool = False) -> dict:
    """对完整验证清单和原始计时重新计数。硬件、预热、峰值及预测比对标记来自原测量。"""
    folder, meta = _run(ref, ("football-bench",))
    config = read_yaml(folder / CONFIG_FILE)
    for k in ("warmup", "passes"):
        _check(type(config[k]) is int and config[k] > 0, "预热或遍历次数无效")
    _check(config["part"] == "val", "只允许验证分区")
    target, val = validation_source(config["model"], config["calibration"])
    _check(target.part == "val" and target.version.dataset == meta["dataset"], "测速数据集不一致")
    task = target.model.card.task
    params, _ = _settings(target.model, val)
    items = [(s.id, target.images / s.id, (s.width, s.height)) for s in target.samples]
    names = [s[0] for s in items]
    _check(names and len(set(names)) == len(names), "缺少验证图或存在重复")
    files = bench._validation_files(runs_dir() / val["ref"], val, items, task)
    device = val["device"]
    gpu = device.startswith("cuda:") and device[5:].isdecimal()
    _check(gpu or device == "cpu", "设备标识无效")
    if formal:
        release, count, cycles = (
            (football_holdout.BOARD, 100, 3)
            if task == "segment"
            else (football_holdout.LOGO, 13, 10)
        )
        _check(
            gpu
            and val["dataset"] == release
            and len(items) == count
            and config["passes"] == cycles
            and config["warmup"] == 15,
            "正式协议的验证版本、设备或次数不符",
        )
    identity = {k: val[k] for k in ("model", "weights_sha256", "dataset", "split_fp")}
    identity["calibration"] = val["ref"]
    _same(meta["inputs"], identity, "测速输入")
    _same(
        config,
        {
            **identity,
            **files,
            "task": task,
            "part": "val",
            "batch": 1,
            "threshold": val["threshold"],
            "params": params,
            "half": False,
            "images": len(items),
            "image_order_fp": fingerprint_of(names),
            "warmup": config["warmup"],
            "passes": config["passes"],
            "elapsed": "path_to_cpu_geometry",
            "cuda_synchronize": gpu,
            "agreement": "exact_mask" if task == "segment" else "sorted_quads_1e-3px_score_1e-5",
        },
        CONFIG_FILE,
    )
    metric = folder / "metrics.json"
    raw = folder / "latency.jsonl"
    report = read_json(metric)
    peak = report["peak_allocated_bytes"]
    hardware = {"device": device}
    if gpu:
        for k in ("torch", "gpu", "cuda"):
            _check(isinstance(report[k], str) and report[k].strip(), "缺少 CUDA 运行环境")
            hardware[k] = report[k]
        _check(type(peak) is int and peak > 0, "显存峰值无效")
    else:
        _check(peak is None, "CPU 计时不应有 CUDA 峰值")
    rows = read_jsonl(raw)
    with raw.open("rb") as f:
        _check(sum(1 for _ in f) == len(rows), "计时记录含空行")
    stats = _stats(rows, names, config["passes"], peak)
    _same(
        report,
        {
            **config,
            **hardware,
            **stats,
            "ref": ref,
            "weights_bytes": target.model.weights.stat().st_size,
            "latency_sha256": hash_file(raw),
        },
        "测速报告",
    )
    _same(meta["summary"], {**stats, "metrics_sha256": hash_file(metric)}, "运行摘要")
    return {"ok": True, "formal": formal, "metrics_sha256": hash_file(metric), **report}


@click.command()
@click.argument("ref")
@click.option("--formal", is_flag=True, help="同时核对两份登记发布版本的 CUDA 测速协议。")
def main(ref, formal):
    """复算一份 football-bench 成功归档，不运行推理。"""
    try:
        with diagnostics_to_stderr():
            result = verify(ref, formal=formal)
    except (
        PitchsideError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        ImportError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

"""专项验证与测速的只读配对。保留命令行顺序，只有满足同一条件的记录才计算差值。"""

from __future__ import annotations

from dataclasses import dataclass

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of

SCHEMA = "football-bench-comparison-v1"
_ACCURACY = {
    "segment": (
        "global_iou",
        "mean_positive_iou",
        "empty_fp_rate",
        "positive_images",
        "empty_images",
    ),
    "obb": ("AP50-95", "AP50", "F1", "precision", "recall", "instances"),
}
_CONDITIONS = (
    "task",
    "dataset",
    "split_fp",
    "part",
    "input_images_fp",
    "image_order_fp",
    "images",
    "warmup",
    "passes",
    "repeat",
    "batch",
    "half",
    "elapsed",
    "agreement",
    "cuda_synchronize",
    "device",
    "gpu",
    "torch",
    "cuda",
)


@dataclass(frozen=True)
class Evidence:
    """来自逐帧复算的两份归档，以及可选的同次硬件测量。"""

    bench: dict
    validation: dict
    verified: dict
    metadata: dict
    profile: dict | None = None

    def check(self):
        b, v, checked = self.bench, self.validation, self.verified
        if (
            b["ok"] is not True
            or checked["ok"] is not True
            or b["part"] != "val"
            or v["simulated"] is not False
            or v["task"] != b["task"]
            or v["dataset_fp"] != checked["dataset_fp"]
            or v.get("raw_fp") != checked.get("raw_fp")
            or v["ref"] != b["calibration"]
            or checked["ref"] != v["ref"]
            or v["thresholds_from"] != v["ref"]
            or checked["metrics_sha256"] != b["calibration_sha256"]
            or b["mismatches"] != 0
            or type(b["batch"]) is not int
            or b["batch"] != 1
            or b["half"] is not False
            or b["repeat"] != b["images"] * b["passes"]
        ):
            raise ConfigError("只接受同模型、同验证来源、批量 1 且关闭半精度的成功测速")
        for key in (
            "model",
            "dataset",
            "split_fp",
            "weights_sha256",
            "part",
            "images",
            "threshold",
            "params",
            "device",
        ):
            if canonical_json(b[key]) != canonical_json(v[key]) or canonical_json(
                v[key]
            ) != canonical_json(checked[key]):
                raise ConfigError(f"测速与专项验证字段不一致，涉及 {key}")
        for key in (
            ("predictions_sha256", "masks_fp")
            if b["task"] == "segment"
            else ("predictions_sha256",)
        ):
            if checked[key] != b[key]:
                raise ConfigError(f"测速与验证逐帧证据不一致，涉及 {key}")

    def conditions(self) -> tuple[dict, list[str]]:
        b, v, p = self.bench, self.validation, self.profile
        key = {
            **{k: b.get(k) for k in _CONDITIONS},
            "dataset_fp": v["dataset_fp"],
            "raw_fp": v.get("raw_fp"),
            "geometry": v["geometry"],
            "operator": v["operator"],
            "env": self.metadata["env"],
            "code": self.metadata["code"],
            "protocol_verified": b["formal"],
        }
        missing = []
        if self.verified["archived_hashes"] is not True:
            missing.append("validation_original_hashes")
        if self.verified.get(_ACCURACY[b["task"]][0]) is None:
            missing.append("primary_accuracy")
        if p is None:
            missing.append("hardware_profile")
        else:
            runtime = p["runtime"]
            key["profile_schema"] = p["schema"]
            key["window"] = p["window"]
            for label in ("hardware_before", "hardware_after"):
                hardware = runtime[label]
                key[label] = hardware
                for name, value in hardware.items():
                    if value is None and name not in missing:
                        missing.append(name)
            for flag in ("matmul_tf32", "cudnn_tf32"):
                if runtime["hardware_before"].get(flag) != runtime["hardware_after"].get(flag):
                    missing.append(f"stable_{flag}")
            key["sampling"] = {
                "sample_ms": p["sample_ms"],
                "psutil": runtime["psutil"],
                "sensors": sorted(k for k, count in p["stats"]["readings"].items() if count),
            }
            if p["sample_ms"] and not p["stats"]["samples"]:
                missing.append("resource_samples")
        return key, missing

    def row(self) -> dict:
        b, v, p = self.bench, self.validation, self.profile
        return {
            "ref": p["ref"] if p else b["ref"],
            "benchmark": b["ref"],
            "validation": v["ref"],
            "model": b["model"],
            "model_settings": {
                "arch": v["arch"],
                "predictor": v["predictor"],
                "imgsz": v["imgsz"],
                "hflip": b["params"].get("hflip", False),
                "threshold": b["threshold"],
                "params": b["params"],
                "weights_bytes": b["weights_bytes"],
                "weights_sha256": b["weights_sha256"],
            },
            "accuracy": {k: self.verified.get(k) for k in _ACCURACY[b["task"]]},
            "timing": {
                **{k + "_ms": 1000 * b[k + "_s"] for k in ("mean", "median", "p95", "min", "max")},
                "serial_fps": b["serial_fps"],
                "peak_allocated_bytes": b["peak_allocated_bytes"],
            },
            "resources": {
                **p["stats"],
                "duration_ns": p["runtime"]["duration_ns"],
                "call_ns": p["runtime"]["call_ns"],
                "sample_ms": p["sample_ms"],
            }
            if p
            else None,
            "digests": {
                "benchmark": b["metrics_sha256"],
                "latency": b["latency_sha256"],
                "validation": b["calibration_sha256"],
                "predictions": b["predictions_sha256"],
                "masks": b.get("masks_fp"),
                "validation_original_hashes": self.verified["archived_hashes"],
                "profile": p["metrics_sha256"] if p else None,
                "resources": p["samples_sha256"] if p else None,
            },
        }


def _delta(base: dict, row: dict, primary: str) -> dict:
    before, after = base["timing"], row["timing"]
    a, b = base["accuracy"][primary], row["accuracy"][primary]
    return {
        "reference": base["ref"],
        "accuracy_pp": 100 * (b - a) if a is not None and b is not None else None,
        "mean_change_pct": 100 * (after["mean_ms"] / before["mean_ms"] - 1),
        "p95_change_pct": 100 * (after["p95_ms"] / before["p95_ms"] - 1),
        "serial_fps_ratio": after["serial_fps"] / before["serial_fps"],
    }


def _overhead(items: list[Evidence]) -> dict:
    if len(items) != 2:
        raise ConfigError("开销核算须先给关闭采样的资源运行，再给开启采样的同模型运行")
    first, second = items
    for item, enabled in zip(items, (False, True), strict=True):
        if item.profile is None or bool(item.profile["sample_ms"]) != enabled:
            raise ConfigError("采样开销对照顺序应为关闭、开启")
    a, b = first.bench, second.bench
    if any(
        a[k] != b[k]
        for k in (
            "model",
            "calibration",
            "calibration_sha256",
            "weights_sha256",
            "params",
            "threshold",
        )
    ):
        raise ConfigError("采样开销只能对比同模型、同权重、同校准的两次测量")
    return {"enabled_ref": second.profile["ref"], "interval_ms": second.profile["sample_ms"]}


def _different(records: list[dict], prefix="") -> list[str]:
    """只列差异路径，便于判断设备、采样周期还是输入清单不同。"""
    result = []
    for key in sorted(set().union(*(r.keys() for r in records))):
        values = [r.get(key) for r in records]
        if all(isinstance(v, dict) for v in values):
            result.extend(_different(values, prefix + key + "."))
        elif len({canonical_json(v) for v in values}) > 1:
            result.append(prefix + key)
    return result


def compare(items: list[Evidence], *, strict: bool = False, overhead: bool = False) -> dict:
    """按完整测量条件分表。旧档案不从当前主机推断历史设备，不合并重复运行。"""
    if not items or len({e.bench["ref"] for e in items}) != len(items):
        raise ConfigError("必须指定不重复的测速运行，原记录与关联资源记录不能重复计入")
    for item in items:
        item.check()
    pair = _overhead(items) if overhead else None
    groups = {}
    for item in items:
        key, missing = item.conditions()
        if overhead:
            key.pop("sampling", None)
        identity = fingerprint_of(key) if not missing else item.bench["ref"]
        group = groups.setdefault(
            identity,
            {
                "conditions": key,
                "conditions_fp": None if missing else identity,
                "missing": missing,
                "primary": _ACCURACY[item.bench["task"]][0],
                "rows": [],
            },
        )
        row = item.row()
        row["delta"] = _delta(group["rows"][0], row, group["primary"]) if group["rows"] else None
        group["rows"].append(row)
    blocks = list(groups.values())
    conflicts = _different([g["conditions"] for g in blocks])
    absent = sorted({key for group in blocks for key in group["missing"]})
    if (strict or overhead) and (len(blocks) > 1 or absent):
        raise ConfigError("拒绝合表，条件不同或证据不足，涉及 " + ", ".join(conflicts + absent))
    return {
        "ok": True,
        "schema": SCHEMA,
        "formal": items[0].bench["formal"],
        "overhead_pair": pair,
        "different_conditions": conflicts,
        "groups": blocks,
    }


def _number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def _mib(value):
    return _number(None if value is None else value / 2**20)


def _text(value):
    if value is None:
        return "—"
    return (
        str(value)
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("|", "／")
        .replace("<", "＜")
        .replace(">", "＞")
        .replace(chr(96), "ʼ")
    )


def markdown(result: dict) -> str:
    """各组独立。第一行是本组对照，保留传入顺序，不汇总打分。"""
    title = "资源采样开销对照" if result["overhead_pair"] else "足球验证精度与单帧速度"
    lines = [
        f"# {title}",
        "",
        "仅包含验证分区，按传入顺序列出，每组首行为对照。单帧时间包含文件读取至 CPU 几何输出。"
        "— 表示缺值或无对照。各组之间不计算差值。",
        "",
    ]
    if result["overhead_pair"]:
        lines.extend(["两次运行的差值包含机器状态波动，传感器读取占比不能直接解释为推理减速。", ""])
    if result["different_conditions"]:
        lines.extend(
            ["分组时存在差异的字段有 " + "、".join(result["different_conditions"]) + "。", ""]
        )
    for index, group in enumerate(result["groups"], 1):
        cond, rows = group["conditions"], group["rows"]
        primary, secondary = _ACCURACY[cond["task"]][:2]
        task = "栏面分割" if cond["task"] == "segment" else "标志四角点"
        hardware = cond.get("hardware_after", {})
        model = cond["gpu"] or hardware.get("cpu")
        lines.extend(
            [
                f"## {index} · {task} · {_text(cond['dataset'])}",
                "",
                f"{_text(cond['device'])} · {_text(model)} · 批量 {cond['batch']} · FP32 请求 · "
                f"预热 {cond['warmup']} 张 · {cond['images']} 张 × {cond['passes']} 遍",
                "",
            ]
        )
        if group["missing"]:
            lines.extend(["该记录只作单独展示，缺少 " + "、".join(group["missing"]) + "。", ""])
        lines.extend(
            [
                f"| 模型 | 长边 | 镜像 | 阈值 | {primary} | {secondary} | 均值 ms | 中位 ms | P95 ms | 串行帧/秒 | 显存峰值 MiB | 权重 MiB | 主指标差 pp | 均值变化 % |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in rows:
            s, t, a, delta = (
                row["model_settings"],
                row["timing"],
                row["accuracy"],
                row["delta"] or {},
            )
            cells = [
                _text(row["model"]),
                str(s["imgsz"]),
                "双次" if s["hflip"] else "单次",
                str(s["threshold"]),
                _number(a[primary], 4),
                _number(a[secondary], 4),
                _number(t["mean_ms"]),
                _number(t["median_ms"]),
                _number(t["p95_ms"]),
                _number(t["serial_fps"]),
                _mib(t["peak_allocated_bytes"]),
                _mib(s["weights_bytes"]),
                _number(delta.get("accuracy_pp")),
                _number(delta.get("mean_change_pct")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        if rows[0]["resources"]:
            lines.extend(
                [
                    "",
                    "| 资源运行 | 采样数 | 设定 / 中位 ms | 进程 CPU % | RSS MiB | 采样显存 MiB | CPU ℃ | GPU ℃ | 读取 ms | 读取占比 % |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in rows:
                r = row["resources"]
                peak = r["sampled_max"]
                cells = [
                    _text(row["ref"]),
                    str(r["samples"]),
                    f"{r['sample_ms']} / {_number(r['interval_ms']['median'])}",
                    _number(r["process_cpu_pct_one_core"]),
                    _mib(peak["rss_bytes"]),
                    _mib(peak["cuda_allocated_bytes"]),
                    _number(peak["cpu_temp_c"], 1),
                    _number(peak["gpu_temp_c"], 1),
                    _number(r["sensor_read_ms"]),
                    _number(r["sensor_read_pct_window"], 4),
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.extend(
                [
                    "",
                    "进程 CPU 以一个逻辑核为 100%。RSS 和温度是整个调用窗口的采样最大值。采样间隔 0 表示关闭。",
                ]
            )
        lines.append("")
        for i, row in enumerate(rows, 1):
            lines.append(f"{i}. {_text(row['benchmark'])} · {_text(row['validation'])}")
        lines.append("")
    return "\n".join(lines)

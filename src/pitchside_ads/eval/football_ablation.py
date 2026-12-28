"""足球专项验证消融表。仅消费已核对的原始逐次记录，不搜索运行或授权测试。"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from statistics import mean, stdev

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_text, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.eval import football_selection as protocol
from pitchside_ads.eval.football_selection import SEEDS

# 顺序与各项阈值由原协议提供；不完整阶段不能将临时第一名传给下一阶段。
STAGES = {
    "board": (
        ("original", protocol.BOARD_GROUPS),
        ("comparison", protocol.REFINEMENTS),
        ("context", protocol.CONTEXT_GROUPS),
        ("lighting", protocol.LIGHT_GROUPS),
        ("fullhd", protocol.FULLHD_GROUPS),
    ),
    "logo": (
        ("original", protocol.LOGO_GROUPS),
        ("comparison", protocol.SHORT_ACCUMULATION),
        ("additional", protocol.LOGO_ADDITIONS),
    ),
}
SCORES = {"board": ("global_iou", "mean_positive_iou"), "logo": ("AP50-95", "AP50")}
STATUS = {"absent": "清单缺组", "pending": "未填引用", "partial": "种子未齐", "complete": "已齐"}


@dataclass(frozen=True)
class Evidence:
    """一份验证归档中的种子级来源、分场景结果和全部有误差的帧。"""

    row: dict
    scenes: dict[str, dict]
    failures: list[dict]


def _require(ok, why):
    if not ok:
        raise ConfigError(why)


def _check_entries(groups: dict[str, list[Evidence]]) -> None:
    flat = [e.row for items in groups.values() for e in items]
    for key in ("dataset_fp", "split_fp", "raw_fp", "ground_truth_fp", "lock", "device"):
        _require(len({r[key] for r in flat}) <= 1, f"跨组 {key} 不一致")
    for key in ("model", "weights_sha256", "mlflow_run", "calibration"):
        _require(len({r[key] for r in flat}) == len(flat), f"重复使用 {key}")
    by_model = {r["model"]: (r["group"], r["seed"]) for r in flat}
    parents = {r["seed"]: (r["model"], r["weights_sha256"]) for r in flat if r["group"] == "union"}
    for r in flat:
        if r["group"] in protocol.PARENT_GROUPS:
            binding = r["parent"], r["parent_sha256"]
            owner = "union", r["seed"]
            _require(
                by_model.setdefault(r["parent"], owner) == owner
                and parents.setdefault(r["seed"], binding) == binding,
                "微调没有使用同种子并集父模型",
            )


def _load_group(group, refs, read, *, mirror=False):
    entries = [read(group, ref, mirror=mirror) for ref in refs]
    seeds = [e.row["seed"] for e in entries]
    _require(
        len(set(seeds)) == len(seeds) and all(type(s) is int and s in SEEDS for s in seeds),
        f"{group} 的种子无效或重复，要求 {SEEDS}",
    )
    for key in ("group_config_fp", "recipe_fp", "arch", "comparable"):
        _require(len({e.row[key] for e in entries}) <= 1, f"{group} 组内 {key} 不一致")
    return sorted(entries, key=lambda e: e.row["seed"])


def _pairs(task, groups):
    """对已有完整组调用原配对比较。基线不齐时仍允许描述统计。"""
    prior = protocol.BOARD_GROUPS[:2] if task == "board" else protocol.LOGO_GROUPS[:1]
    paired = {}
    for stage, names in STAGES[task]:
        ready = tuple(g for g in names if len(groups[g]) == len(SEEDS))
        original = stage == "original"
        if not ready or (original and not set(prior) <= set(ready)):
            return paired, None
        order = ready if original else (*prior, *ready)
        rows = [e.row for g in order for e in groups[g]]
        result = protocol._select(rows, order, prior, *SCORES[task], preserve_best=not original)
        if task == "board" and original:
            expected = int(result["baseline_group"][-1])
            _require(
                all(e.row["mask_ratio"] == expected for e in groups["boundary"]),
                "边界加权组的倍率与基线不一致",
            )
        for name in ready:
            paired[name] = (result["baseline_group"], result["groups"][name])
        if ready != names:
            return paired, None
        prior = (result["selected_group"],)
    # 完整时再由原始公开协议核对所有阶段的参照和结果。不生成选模记录。
    selector = protocol.select_board_protocol if task == "board" else protocol.select_logo_protocol
    full = selector([e.row for group in groups.values() for e in group])
    for stage, names in STAGES[task]:
        for name in names:
            _require(
                paired[name] == (full[stage]["baseline_group"], full[stage]["groups"][name]),
                f"{stage}/{name} 与选模协议计算不一致",
            )
    return paired, full


def _mirrors(groups, refs, read, training, paired):
    winner = training["selected_group"]
    groups["hflip"] = _load_group(winner, refs, read, mirror=True)
    owners = {e.row["seed"]: e.row for e in groups[winner]}
    # 镜像只改变推理方式和验证记录，相同种子须沿用同一个模型。
    for item in groups["hflip"]:
        row = item.row
        source = owners[row["seed"]]
        keys = (
            "model",
            "weights_sha256",
            "training_commit",
            "mlflow_run",
            "group_config_fp",
            "config_fp",
            "recipe_fp",
            "arch",
            "predictor",
            "ground_truth_fp",
            "dataset_fp",
            "split_fp",
            "raw_fp",
            "lock",
            "device",
        )
        _require(
            all(row[key] == source[key] for key in keys)
            and row["metrics_sha256"] != source["metrics_sha256"],
            "镜像没有绑定原训练组的同一种子或独立验证记录",
        )
    if len(groups["hflip"]) == len(SEEDS):
        single = [e.row for e in groups[winner]]
        flipped = [e.row for e in groups["hflip"]]
        result = protocol._select(
            [*single, *flipped], (winner, "hflip"), (winner,), *SCORES["board"], preserve_best=True
        )
        paired["hflip"] = winner, result["groups"]["hflip"]


def _stats(rows):
    result = {}
    for key in ("primary", "secondary", "precision", "recall", "tp", "fp", "fn"):
        values = [r[key] for r in rows]
        ok = len(values) == len(SEEDS) and None not in values
        result[key + "_mean"] = mean(values) if ok else None
        result[key + "_sd"] = stdev(values) if ok else None
    return result


def _table(task, groups, listed, paired):
    index = {g: stage for stage, names in STAGES[task] for g in names}
    index["hflip"] = "inference"
    primary, secondary = SCORES[task]
    summary, seeds, scenes, failures = [], [], [], []
    for group, items in groups.items():
        rows = [e.row for e in items]
        missing = [s for s in SEEDS if s not in {r["seed"] for r in rows}]
        if group not in listed:
            status = "absent"
        elif not rows:
            status = "pending"
        else:
            status = "partial" if missing else "complete"
        identity = ("dataset", "dataset_fp", "split_fp", "geometry", "device")
        common = dict(
            task=task,
            part="val",
            stage=index[group],
            group=group,
            primary_metric=primary,
            secondary_metric=secondary,
            unit="pixels" if task == "board" else "boxes",
            **{k: rows[0][k] for k in identity if rows},
        )
        baseline, scores = paired.get(group, (None, {}))
        pairs = {p["seed"]: p for p in scores.get("by_seed", [])}
        checks = scores.get("checks")
        stats = _stats(rows)
        if scores:
            # 与原选择器保持同一十进制比较和标准差舍入。
            for key in ("primary", "secondary"):
                stats[key + "_mean"] = scores[key + "_mean"]
                stats[key + "_sd"] = scores[key + "_stdev"]
        summary.append(
            {
                **common,
                "status": status,
                "n": len(rows),
                "missing_seeds": ",".join(map(str, missing)),
                "baseline": baseline,
                **stats,
                "primary_delta": scores.get("primary_mean_delta"),
                "secondary_delta": scores.get("secondary_mean_delta"),
                "paired_delta_sd": stdev(p["primary_delta"] for p in pairs.values())
                if pairs
                else None,
                "improved_seeds": scores.get("improved_seeds"),
                "passed": scores.get("eligible") if checks is not None else None,
                "failed_checks": ",".join(k for k, ok in (checks or {}).items() if not ok),
            }
        )
        for item in items:
            r = item.row
            delta = pairs.get(r["seed"], {})
            seeds.append(
                {
                    **common,
                    **r,
                    "baseline": baseline,
                    "primary_delta": delta.get("primary_delta"),
                    "secondary_delta": delta.get("secondary_delta"),
                }
            )
            source = {key: r[key] for key in ("seed", "threshold", "model", "calibration")}
            failures.extend({**common, **source, **f} for f in item.failures)
        if missing:
            continue
        for scene in sorted(items[0].scenes):
            values = [item.scenes[scene] for item in items]
            _require(
                len({(v["images"], v["targets"]) for v in values}) == 1,
                f"{group}/{scene} 场景分母不符",
            )
            scenes.append(
                {
                    **common,
                    "scene": scene,
                    "images": values[0]["images"],
                    "targets": values[0]["targets"],
                    **_stats(values),
                }
            )
    return {"groups": summary, "seeds": seeds, "scenes": scenes, "failures": failures}


def assemble(task, manifest, read, *, require_complete=False):
    """读取指定引用。清单格式和路径在调用本函数之前统一验证。"""
    listed = set(manifest["groups"])
    groups = {
        g: _load_group(g, manifest["groups"].get(g, []), read)
        for _, names in STAGES[task]
        for g in names
    }
    _check_entries(groups)
    paired, training = _pairs(task, groups)
    if task == "board" and training and training["selected_group"] not in protocol.BOARD_GROUPS[:3]:
        if "hflip" in manifest:
            listed.add("hflip")
        _mirrors(groups, manifest.get("hflip", []), read, training, paired)
    elif "hflip" in manifest:
        raise ConfigError("只有完成全部训练组的稠密栏面赢家可以追加镜像验证")
    report = _table(task, groups, listed, paired)
    missing = [
        f"{g['group']} [{g['missing_seeds']}]" for g in report["groups"] if g["missing_seeds"]
    ]
    if missing and require_complete:
        raise ConfigError("缺少验证组或种子 " + "、".join(missing))
    return report


def _fmt(value):
    return "—" if value is None else f"{value:.5f}"


def _spread(row, name):
    if row[name + "_mean"] is None:
        return "—"
    return f"{_fmt(row[name + '_mean'])} ± {_fmt(row[name + '_sd'])}"


def markdown(report):
    groups = report["groups"]
    task = groups[0]["task"]
    board = task == "board"
    primary, secondary = SCORES[task]
    complete = sum(r["status"] == "complete" for r in groups)
    title = "SoccerNet 可见栏面" if board else "ExposureEngine 栏内标志"
    source = report["seeds"][0] if report["seeds"] else None
    lines = [
        f"# {title}验证集消融表",
        "",
        f"数据版本 `{source['dataset']}`，评估几何 `{source['geometry']}`，设备 `{source['device']}`。"
        if source
        else "清单中尚无已归档的验证结果。",
        "",
        f"已齐 {complete}/{len(groups)} 组，共 {len(report['seeds'])} 份验证归档。"
        "仅使用验证分区，未齐组不算均值。" + ("镜像为同一模型的额外验证。" if board else ""),
        "",
        "指标保留 0 到 1 的量纲。均值 ± 样本标准差来自同一批验证样本上的三个训练种子。"
        "差值按同种子与本阶段参照相减，负数表示下降。"
        "门槛只反映数值条件，不能证明统计显著或替代正式选模。",
        "",
        f"| 组别 | 状态 | 缺种子 | {primary} | {secondary} | 参照 | 主指标均差 | 提高次数 | 数值门槛 |",
        "|---|---|---|---:|---:|---|---:|---:|---|",
    ]
    for row in groups:
        wins = row["improved_seeds"]
        passed = {True: "通过", False: "未通过", None: "—"}[row["passed"]]
        lines.append(
            f"| {row['group']} | {STATUS[row['status']]} | {row['missing_seeds'] or '—'} | "
            f"{_spread(row, 'primary')} | {_spread(row, 'secondary')} | {row['baseline'] or '—'} | "
            f"{_fmt(row['primary_delta'])} | {wins if wins is not None else '—'} | {passed} |"
        )
    lines.extend(
        [
            "",
            "## 各种子的主指标与阈值",
            "",
            "单元格依次给出主指标和验证阈值。表内保留五位小数，完整数值见 [seeds.csv](seeds.csv)。",
            "实例按检测置信度筛选，稠密模型按像素概率筛选。"
            if board
            else "阈值用于统计 TP、FP 和 FN，AP 使用完整排序。",
            "",
            "| 组别 | 种子 42 | 种子 137 | 种子 2026 |",
            "|---|---:|---:|---:|",
        ]
    )
    by_seed = {
        (r["group"], r["seed"]): f"{_fmt(r['primary'])} / {_fmt(r['threshold'])}"
        for r in report["seeds"]
    }
    for item in groups:
        name = item["group"]
        lines.append(
            "| " + " | ".join([name, *(by_seed.get((name, s), "—") for s in SEEDS)]) + " |"
        )
    lines.extend(
        [
            "",
            "## 分场景结果",
            "",
            (
                "按整帧是否含球网统计，误报与漏检按像素计。"
                if board
                else "按比赛统计，误报与漏检按各自验证 F1 阈值下的四角框计。AP 采用完整排序。"
            ),
            "",
            f"| 组别 | 场景 | 图数 | {primary} | 平均误报 | 平均漏检 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["scenes"]:
        lines.append(
            f"| {row['group']} | {row['scene']} | {row['images']} | "
            f"{_spread(row, 'primary')} | {row['fp_mean']:.2f} | {row['fn_mean']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 误差回查",
            "",
            "每组列出误报与漏检之和最大的一张验证图，平手按种子和归档顺序取首张。"
            "无误差的组不列。全部存在误差的图见 [failures.csv](failures.csv)。",
            "",
            "| 组别 | 种子 | 场景 | 图像 | 误报 | 漏检 |",
            "|---|---:|---|---|---:|---:|",
        ]
    )
    for item in groups:
        rows = [r for r in report["failures"] if r["group"] == item["group"]]
        if rows:
            worst = max(rows, key=lambda r: r["fp"] + r["fn"])
            lines.append(
                f"| {worst['group']} | {worst['seed']} | {worst['scene']} | "
                f"{worst['image']} | {worst['fp']} | {worst['fn']} |"
            )
    lines.extend(
        [
            "",
            "逐次训练、验证引用和阈值见 [seeds.csv](seeds.csv)。"
            "各项数值条件见 [groups.csv](groups.csv)，分场统计见 [scenes.csv](scenes.csv)。",
            "",
            "本表仅核对验证归档和本地训练元数据。未回读原图、发布标签、权重或远端追踪记录。"
            + (
                "栏面仅复算归档的逐帧计数关系，未逐像素核验。"
                if board
                else "标志从归档四角点复算匹配和 AP。"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _columns(name):
    prefix = "task part stage group primary_metric secondary_metric unit dataset dataset_fp split_fp geometry device "
    stats = " ".join(
        f"{key}_mean {key}_sd"
        for key in ("primary", "secondary", "precision", "recall", "tp", "fp", "fn")
    )
    fields = {
        "groups": "status n missing_seeds baseline "
        + stats
        + " primary_delta secondary_delta paired_delta_sd improved_seeds passed failed_checks",
        "seeds": (
            "seed primary secondary baseline primary_delta secondary_delta threshold images targets "
            "precision recall tp fp fn imgsz model arch predictor "
            "calibration training_commit validation_commit mlflow_run recipe_fp config_fp "
            "group_config_fp raw_fp ground_truth_fp lock comparable "
            "weights_sha256 metrics_sha256 predictions_sha256 masks_fp mask_ratio parent parent_sha256"
        ),
        "scenes": "scene images targets " + stats,
        "failures": "seed threshold model calibration scene image tp fp fn",
    }
    return (prefix + fields[name]).split()


def export(report, folder, *, manifest_fp):
    """仅写入调用方提供的空暂存目录。CSV 使用 UTF-8 BOM 适配本机表格工具。"""
    atomic_write_text(folder / "report.md", markdown(report))
    for name, rows in report.items():
        stream = io.StringIO(newline="")
        fields = _columns(name)
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic_write_text(folder / f"{name}.csv", "\ufeff" + stream.getvalue())
    digest = {
        "schema": "football-validation-ablation-v1",
        "manifest_fp": manifest_fp,
        "complete": all(g["status"] == "complete" for g in report["groups"]),
        "sha256": {path.name: hash_file(path) for path in sorted(folder.iterdir())},
    }
    write_json(folder / "manifest.json", digest)
    return digest

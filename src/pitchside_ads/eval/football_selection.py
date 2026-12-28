"""足球专项验证集三种子选模，见 docs/football-ablation.md。

调用方负责核对实验身份、追踪和验证划分。此模块只使用给定的四列数值和组别，
不加载权重、读取文件或访问测试集。选择门槛是实验约定，不能解释为显著性检验。
"""

from __future__ import annotations

from fractions import Fraction
from statistics import mean, stdev

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of

SEEDS = (42, 137, 2026)
BOARD_GROUPS = ("ratio4", "ratio2", "boundary", "union", "union_edge")
LOGO_GROUPS = ("default", "rotation", "strip")
REFINEMENTS = ("tune", "phase", "large", "detail", "fragments", "background", "joint", "tilt")
SHORT_ACCUMULATION = tuple(f"{g}_n8" for g in LOGO_GROUPS)
CONTEXT_GROUPS = ("native", "native_tilt", "fusion", "fusion_native", "fusion_tilt")
LIGHT_GROUPS = ("light",)
FULLHD_GROUPS = ("fullhd",)
PARENT_GROUPS = REFINEMENTS + LIGHT_GROUPS + FULLHD_GROUPS
ALL_BOARD_GROUPS = BOARD_GROUPS + REFINEMENTS + CONTEXT_GROUPS + LIGHT_GROUPS + FULLHD_GROUPS
PROTOTYPE_GROUPS = (
    "strip_proto_n8",
    "strip_window_proto_n8",
    "rotation_proto_n8",
    "default_proto_n8",
)
LOGO_ADDITIONS = ("strip_window_n8", *PROTOTYPE_GROUPS)
ALL_LOGO_GROUPS = LOGO_GROUPS + SHORT_ACCUMULATION + LOGO_ADDITIONS
MIN_GAIN = Fraction("0.005")
MIN_WINS = 2


def _metric(row: dict, key: str) -> Fraction:
    value = row.get(key)
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ConfigError(f"{row['group']} 种子 {row['seed']} 的 {key} 须为 [0, 1] 内的有限数")
    # 按 JSON 数字的往返十进制表示精确比较，避免 0.565 - 0.560 一类减法舍入跨过门槛。
    return Fraction(str(value))


def _index(
    rows: list[dict], groups: tuple[str, ...]
) -> dict[str, dict[int, tuple[Fraction, Fraction]]]:
    if not isinstance(rows, list):
        raise ConfigError("选模输入须为验证结果列表")
    values = {group: {} for group in groups}
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ConfigError(f"选模第 {number} 行须为字典")
        group, seed = row.get("group"), row.get("seed")
        if not isinstance(group, str) or group not in groups:
            raise ConfigError(f"选模第 {number} 行的组别无效，预期 {', '.join(groups)}")
        if type(seed) is not int or seed not in SEEDS:
            raise ConfigError(f"{group} 第 {number} 行的种子无效，预期 {SEEDS}")
        if seed in values[group]:
            raise ConfigError(f"{group} 种子 {seed} 的验证结果重复")
        values[group][seed] = _metric(row, "primary"), _metric(row, "secondary")
    missing = [f"{g}/{s}" for g in groups for s in SEEDS if s not in values[g]]
    if missing:
        raise ConfigError(f"缺少验证结果 {', '.join(missing)}")
    return values


def _select(
    rows: list[dict],
    groups: tuple[str, ...],
    baselines: tuple[str, ...],
    primary_metric: str,
    secondary_metric: str,
    *,
    preserve_best: bool = False,
) -> dict:
    data = _index(rows, groups)
    means = {g: mean(data[g][s][0] for s in SEEDS) for g in groups}
    # max 保留首个最大值，基线与候选平手时按事先规定的组序处理，不依赖输入顺序。
    baseline = max(baselines, key=means.__getitem__)
    ref = data[baseline]
    summaries = {}
    for group in groups:
        scores = data[group]
        primary = [scores[s][0] for s in SEEDS]
        secondary = [scores[s][1] for s in SEEDS]
        paired = []
        for seed in SEEDS:
            p, q = scores[seed]
            p0, q0 = ref[seed]
            paired.append(
                {
                    "seed": seed,
                    "primary": float(p),
                    "secondary": float(q),
                    "primary_delta": float(p - p0),
                    "secondary_delta": float(q - q0),
                }
            )
        wins = sum(scores[s][0] > ref[s][0] for s in SEEDS)
        gain = means[group] - means[baseline]
        secondary_gain = mean(scores[s][1] - ref[s][1] for s in SEEDS)
        # 原倍率比较只看均值，不套用后续替换门槛。所有配对差均相对获选基线。
        checks = (
            None
            if group in baselines
            else {
                "primary_gain": gain >= MIN_GAIN,
                "paired_wins": wins >= MIN_WINS,
                "secondary_non_decreasing": secondary_gain >= 0,
            }
        )
        if checks is not None and preserve_best:
            checks["best_non_decreasing"] = max(primary) >= max(ref[s][0] for s in SEEDS)
        summaries[group] = {
            "primary_mean": float(means[group]),
            "primary_stdev": stdev(primary),
            "secondary_mean": float(mean(secondary)),
            "secondary_stdev": stdev(secondary),
            "primary_mean_delta": float(gain),
            "secondary_mean_delta": float(secondary_gain),
            "improved_seeds": wins,
            "by_seed": paired,
            "checks": checks,
            "eligible": group == baseline if checks is None else all(checks.values()),
            "best_seed": max(SEEDS, key=lambda seed, current=scores: current[seed][0]),
        }
    chosen = max((g for g in groups if summaries[g]["eligible"]), key=means.__getitem__)
    return {
        "primary_metric": primary_metric,
        "secondary_metric": secondary_metric,
        "seeds": list(SEEDS),
        "rule": {
            "baseline_order": list(baselines),
            "group_order": list(groups),
            "min_primary_gain": float(MIN_GAIN),
            "min_improved_seeds": MIN_WINS,
            "min_secondary_gain": 0.0,
            "preserve_best": preserve_best,
            "seed_tie_break": "smallest_seed",
        },
        "groups": summaries,
        "baseline_group": baseline,
        "selected_group": chosen,
        "selected_seed": summaries[chosen]["best_seed"],
    }


def select_board(rows: list[dict]) -> dict:
    """输入 group、seed、primary（全局 IoU）、secondary（正帧平均 IoU），共 15 行。"""
    return _select(rows, BOARD_GROUPS, BOARD_GROUPS[:2], "global_iou", "mean_positive_iou")


def select_logo(rows: list[dict]) -> dict:
    """输入 group、seed、primary（四角点 AP50–95）、secondary（AP50），共 9 行。"""
    return _select(rows, LOGO_GROUPS, LOGO_GROUPS[:1], "AP50-95", "AP50")


def _two_stages(rows, first_groups, additions, choose_first):
    """先按原规则决定对照，再以原赢家作为唯一基线比较等预算追加实验。"""
    _index(rows, first_groups + additions)
    original = choose_first([r for r in rows if r["group"] in first_groups])
    baseline = original["selected_group"]
    groups = (baseline, *additions)
    final = _select(
        [r for r in rows if r["group"] in groups],
        groups,
        (baseline,),
        original["primary_metric"],
        original["secondary_metric"],
        preserve_best=True,
    )
    return {
        "original": original,
        "comparison": final,
        "selected_group": final["selected_group"],
        "selected_seed": final["selected_seed"],
    }


def select_final_board(rows: list[dict]) -> dict:
    """五组原始方法与八组同父权重的独立微调，共 39 行。"""
    return _two_stages(rows, BOARD_GROUPS, REFINEMENTS, select_board)


def select_final_logo(rows: list[dict]) -> dict:
    """三组原始几何与三组调整累积的对应实验，共 18 行。"""
    return _two_stages(rows, LOGO_GROUPS, SHORT_ACCUMULATION, select_logo)


def _next_stage(rows, previous, additions, name):
    """用上一次选中的组作本轮唯一对照，保留全部已完成的选择依据。"""
    baseline = previous["selected_group"]
    groups = (baseline, *additions)
    prior = previous["comparison"]
    stage = _select(
        [r for r in rows if r["group"] in groups],
        groups,
        (baseline,),
        prior["primary_metric"],
        prior["secondary_metric"],
        preserve_best=True,
    )
    return {
        **previous,
        name: stage,
        "selected_group": stage["selected_group"],
        "selected_seed": stage["selected_seed"],
    }


def select_board_protocol(rows: list[dict]) -> dict:
    """前四阶段按原规则选出一组，再与原尺寸微调比较，共 60 份训练。"""
    _index(rows, ALL_BOARD_GROUPS)
    first = [r for r in rows if r["group"] in BOARD_GROUPS + REFINEMENTS]
    context = _next_stage(rows, select_final_board(first), CONTEXT_GROUPS, "context")
    lighting = _next_stage(rows, context, LIGHT_GROUPS, "lighting")
    return _next_stage(rows, lighting, FULLHD_GROUPS, "fullhd")


def select_logo_protocol(rows: list[dict]) -> dict:
    """保留原几何和调整累积的两次选择，追加候选只比较第二次的赢家。"""
    _index(rows, ALL_LOGO_GROUPS)
    previous = select_final_logo([r for r in rows if r["group"] not in LOGO_ADDITIONS])
    return _next_stage(rows, previous, LOGO_ADDITIONS, "additional")


def logo_conditions(group: str) -> dict:
    """只列锁定配方应产生的实际计数，允许随机的取景次数另行记录。"""
    if group not in ALL_LOGO_GROUPS:
        raise ConfigError("未知标志定位组")
    short = group.endswith("_n8")
    return {
        "steps": 204 if short else 25,
        "nonzero_lr_steps": 203 if short else 24,
        "pure_single_steps": 25 if short else 2,
        "tail_batches": 0 if short else 15,
        "stacked": 1330 if group.startswith("strip") else 0,
        "window_donors": 3990 if "_window_" in group else 0,
        "prototype_forwards": 5 if group in PROTOTYPE_GROUPS else 0,
        "prototype_targets": 69 if group in PROTOTYPE_GROUPS else 0,
        "prototype_parameters": 387 if group in PROTOTYPE_GROUPS else 0,
    }


def verify_logo_conditions(rows: list[dict]) -> None:
    """从已提交的实际计数复核，未启用子窗时不能出现任何取景记录。"""
    calibrated = None
    by_seed = {}
    for row in rows:
        group = row["group"]
        expected = logo_conditions(group)
        evidence = row.get("sampling")
        if not isinstance(evidence, dict) or any(
            type(evidence.get(k)) is not int or evidence[k] != v for k, v in expected.items()
        ):
            raise ConfigError(f"{group} 的标志更新、尾批或拼接计数不符")
        if group in PROTOTYPE_GROUPS:
            before, after = row.get("projection_before"), row.get("projection_after")
            if not (
                all(
                    isinstance(values, list)
                    and len(values) == 3
                    and all(
                        isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")
                        for x in values
                    )
                    for values in (before, after)
                )
                and len(set(before + after)) == 6
                and by_seed.setdefault(row["seed"], before) == before
                and (calibrated is None or calibrated == after)
            ):
                raise ConfigError(f"{group} 的三层分类投影与配对种子或共同支持集不符")
            calibrated = after
        elif "projection_before" in row or "projection_after" in row:
            raise ConfigError(f"{group} 无原型初始化却包含投影记录")
        applied = evidence.get("windows")
        eligible = evidence.get("eligible")
        excluded = evidence.get("excluded_boxes")
        if not (
            all(type(x) is int for x in (applied, eligible, excluded))
            and (
                0 < applied <= eligible <= expected["window_donors"] and excluded >= applied
                if expected["window_donors"]
                else applied == eligible == excluded == 0
            )
        ):
            raise ConfigError(f"{group} 的标志子窗取景记录不符")


def context_conditions(group: str) -> dict:
    """登记约定的五组独立初始化参数和可选语义来源。"""
    from pitchside_ads.models.dino_features import SHA256

    if group not in CONTEXT_GROUPS:
        raise ConfigError("未知整图上下文组")
    fusion = group.startswith("fusion")
    return {
        "fusion": fusion,
        "phase": group != "fusion",
        "degrees": 6.0 if group.endswith("_tilt") else 4.0,
        "imgsz": 960 if group == "fusion" else 1536,
        "semantic_sha256": SHA256 if fusion else None,
    }


def refinement_conditions(group: str) -> dict:
    """每个同父微调组只允许已登记的训练设置。"""
    if group not in PARENT_GROUPS:
        raise ConfigError("未知微调组")
    size = 960 if group in ("tune", "phase") else 1536
    return {
        "imgsz": 1920 if group in FULLHD_GROUPS else size,
        "phase": group not in ("tune", "large", *LIGHT_GROUPS),
        "fragment_gain": 2.0 if group in ("fragments", "joint", *FULLHD_GROUPS) else 0.0,
        "background_gain": 4.0 if group in ("background", "joint") else 0.0,
        "degrees": 6.0 if group == "tilt" else 4.0,
    }


def light_conditions(seed: int, source_sha256: str) -> dict:
    """按 [13, seed, index, epoch] 独立重放 32 轮 × 100 张，固定训练增强的计数。"""
    if type(seed) is not int or seed not in SEEDS:
        raise ConfigError("局部光照实验的种子不符")
    shadow, glare, skipped = {
        42: (522, 526, 2152),
        137: (546, 550, 2104),
        2026: (496, 554, 2150),
    }[seed]
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(c not in "0123456789abcdef" for c in source_sha256)
    ):
        raise ConfigError("局部光照的源码摘要无效")
    return {
        "protocol": "board-local-exposure-v1",
        "source_sha256": source_sha256,
        "seed": seed,
        "imgsz": 1536,
        "samples": 3200,
        "shadow": shadow,
        "glare": glare,
        "skipped": skipped,
    }


def verify_lineage(rows: list[dict], stats: dict) -> None:
    """在每行身份与各阶段分数复算后，核对父权重、倍率与语义来源。"""
    ratio = int(stats["original"]["baseline_group"][-1])
    light_source = None
    parents = {r["seed"]: r for r in rows if r["group"] == "union"}
    for row in rows:
        group = row["group"]
        if group == "boundary" and row.get("mask_ratio") != ratio:
            raise ConfigError("加权实例组没有使用获选倍率")
        if group in CONTEXT_GROUPS and (
            "parent" in row
            or "parent_sha256" in row
            or any(
                k not in row or type(row[k]) is not type(v) or row[k] != v
                for k, v in context_conditions(group).items()
            )
        ):
            raise ConfigError("整图语义组的独立初始化、图像尺寸、相位、旋转或权重来源不一致")
        if group in FULLHD_GROUPS and any(
            k not in row or type(row[k]) is not type(v) or row[k] != v
            for k, v in refinement_conditions(group).items()
        ):
            raise ConfigError("原尺寸微调的尺寸、相位、损失或旋转参数不一致")
        if group in LIGHT_GROUPS:
            exposure = row.get("local_exposure")
            if not isinstance(exposure, dict) or row.get("imgsz") != 1536:
                raise ConfigError("缺少局部光照记录或输入尺寸不符")
            if light_source is None:
                light_source = exposure.get("source_sha256")
            expected_light = light_conditions(row["seed"], light_source)
            if canonical_json(exposure) != canonical_json(expected_light):
                raise ConfigError("局部光照协议、采样计数或实现摘要不一致")
        elif "local_exposure" in row:
            raise ConfigError("普通训练记录混入局部光照参数")
        if group not in PARENT_GROUPS:
            continue
        expected = parents[row["seed"]]
        if (
            not expected.get("model")
            or not expected.get("weights_sha256")
            or row.get("parent") != expected["model"]
            or row.get("parent_sha256") != expected["weights_sha256"]
        ):
            raise ConfigError("微调权重与同种子并集父模型不一致")


def finalize_selection(
    rows: list[dict], training: dict, hflip: list[dict] | None = None
) -> tuple[dict, dict, str]:
    """训练组确定后仅比较该组三个种子的单次与双次推理，不把校准算作新训练。"""
    group = training["selected_group"]
    baseline = [r for r in rows if r["group"] == group]
    evidence = {"rows": rows}
    stats = training
    selected = baseline
    if any("hflip" in row for row in rows):
        raise ConfigError("普通训练表不能混入镜像记录")
    if group in ALL_LOGO_GROUPS or group in {"ratio4", "ratio2", "boundary"}:
        if hflip is not None:
            raise ConfigError("非稠密赢家不接受镜像对照")
    else:
        if not isinstance(hflip, list) or len(hflip) != len(SEEDS):
            raise ConfigError("稠密训练赢家须有三份独立镜像验证")
        varying = {
            "primary",
            "secondary",
            "calibration",
            "metrics_sha256",
            "threshold",
            "validation_commit",
        }
        by_seed = {r["seed"]: r for r in baseline}
        used = {r["calibration"] for r in rows}
        for row in hflip:
            if (
                not isinstance(row, dict)
                or row.get("hflip") is not True
                or type(row.get("seed")) is not int
            ):
                raise ConfigError("镜像记录的模式或种子不合法")
            source = by_seed.get(row["seed"])
            ref = row.get("calibration")
            if (
                source is None
                or row.keys() != source.keys() | {"hflip"}
                or not varying <= row.keys()
                or any(
                    canonical_json(row[k]) != canonical_json(source[k])
                    for k in source.keys() - varying
                )
                or not isinstance(ref, str)
                or not ref
                or ref in used
                or type(row["threshold"]) not in (float, int)
                or row["threshold"] not in [i / 20 for i in range(1, 20)]
                or not row["validation_commit"]
                or row["metrics_sha256"] == source["metrics_sha256"]
            ):
                raise ConfigError("镜像验证与训练赢家同种子身份、权重、规格或独立校准不符")
            used.add(ref)
        comparison = _select(
            [{**r, "group": "single"} for r in baseline] + [{**r, "group": "hflip"} for r in hflip],
            ("single", "hflip"),
            ("single",),
            "global_iou",
            "mean_positive_iou",
            preserve_best=True,
        )
        if comparison["selected_group"] == "hflip":
            selected = hflip
        stats = {
            **training,
            "training_seed": training["selected_seed"],
            "selected_seed": comparison["selected_seed"],
            "inference": comparison,
        }
        evidence["hflip"] = hflip
    chosen = next(r for r in selected if r["seed"] == stats["selected_seed"])
    return stats, chosen, fingerprint_of({**evidence, "selection": stats})

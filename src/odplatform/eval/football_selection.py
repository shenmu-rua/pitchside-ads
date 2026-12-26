"""足球专项验证集三种子选模，见 docs/football-ablation.md。

调用方负责核对实验身份、追踪和验证划分。此模块只使用给定的四列数值和组别，
不加载权重、读取文件或访问测试集。选择门槛是实验约定，不能解释为显著性检验。
"""

from __future__ import annotations

from fractions import Fraction
from statistics import mean, stdev

from odplatform.common.errors import ConfigError

SEEDS = (42, 137, 2026)
BOARD_GROUPS = ("ratio4", "ratio2", "boundary", "union", "union_edge")
LOGO_GROUPS = ("default", "rotation", "strip")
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

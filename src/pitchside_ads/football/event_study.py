"""离线计时诊断。按人工审核范围裁切原始观察，不读取价格、原报告修订和轨迹。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import pairwise

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.event_truth import (
    INVALID,
    KINDS,
    MAX_INTERVALS,
    REVIEWED,
    fields,
    identifier,
    require,
    validate_truth,
)
from pitchside_ads.football.export_verify import _safe
from pitchside_ads.football.exposure import Observation, Rules, compute
from pitchside_ads.football.tracks import Event, evaluate_events, events_from_report

_REASONS = {
    "estimated_end",
    "unverified_clock",
    "not_searched",
    "incomplete_search",
    "missing_timestamp",
}
_DELTA = (
    "predicted_ms",
    "truth_ms",
    "duration_error_ms",
    "abs_duration_error_ms",
    "equivalent_ms",
    "predicted_count",
    "truth_count",
    "count_error",
    "abs_count_error",
    "tp",
    "fp",
    "fn",
)


@dataclass(frozen=True, slots=True)
class TimedObservation:
    frame_index: int
    observation: Observation
    unavailable: str | None = None


def scenarios(rules, changes, min_iou):
    require(
        type(min_iou) in (float, int) and 0 < min_iou <= 1, "请显式指定 (0,1] 范围的事件时间 IoU"
    )
    require(type(rules) is Rules and identifier(rules.version), "须给出已登记的完整基线规则")
    require(type(changes) in (tuple, list) and len(changes) <= 12, "每次最多比较十二个单变量情景")
    result = [(None, rules)]
    seen = set()
    for item in changes:
        fields(item, ("field", "value"), "单变量规则")
        name, value = item["field"], item["value"]
        require(
            type(name) is str
            and name in Rules.__dataclass_fields__
            and name != "version"
            and type(value) in (int, float)
            and value != getattr(rules, name)
            and (name, value) not in seen,
            "仅允许修改一个数值规则，拒绝重复情景和规则外参数",
        )
        seen.add((name, value))
        result.append((dict(item), replace(rules, **{name: value})))
    return result


def _validate_rows(rows):
    previous = -1
    end = 0
    candidates = set()
    require(len(rows) <= MAX_INTERVALS, "观察序列超出离线核对上限")
    for row in rows:
        require(
            type(row) is TimedObservation
            and type(row.frame_index) is int
            and row.frame_index > previous
            and type(row.observation) is Observation
            and row.observation.start_ms >= end
            and (row.unavailable is None or row.unavailable in _REASONS),
            "须按原始帧序提供不重叠的观察和已登记的排除原因",
        )
        obs = row.observation
        for c in obs.candidates:
            require(
                c.id not in candidates and (c.brand_id is None or identifier(c.brand_id)),
                "候选编号重复或品牌无效",
            )
            candidates.add(c.id)
        previous, end = row.frame_index, obs.end_ms


def _coverage(clip, rows, ends):
    """时间分区互斥。片段之前的采样不携带到新片段，缺口不靠相邻帧填补。"""
    start, end = clip["start_ms"], clip["end_ms"]
    if clip["review"] not in REVIEWED:
        reason = clip["kind"] if clip["kind"] in ("missing", "unclassified") else clip["review"]
        return [{"start_ms": start, "end_ms": end, "reason": reason}], []
    windows = []
    selected = []

    def append(a, b, reason):
        if a >= b:
            return
        if windows and windows[-1]["reason"] == reason:
            windows[-1]["end_ms"] = b
        else:
            windows.append({"start_ms": a, "end_ms": b, "reason": reason})

    cursor = start
    index = bisect_right(ends, start)
    while index < len(rows):
        item = rows[index]
        obs = item.observation
        if obs.start_ms >= end:
            break
        a, b = max(start, obs.start_ms), min(end, obs.end_ms)
        append(cursor, a, "sample_gap")
        reason = item.unavailable
        if not reason and obs.start_ms < start:
            reason = "pre_boundary_sample"
        append(a, b, reason)
        if not reason:
            selected.append(replace(obs, start_ms=a, end_ms=b, cut_id=f"{clip['id']}:{obs.cut_id}"))
        cursor = b
        index += 1
    append(cursor, end, "sample_gap")
    return windows, selected


def _human(clip, windows, budget):
    """在可核对窗口和人工切镜内，把同品牌相接或重叠的不同广告位合成一个事件。"""
    cuts = clip["cuts_ms"]
    bins = []
    for interval in windows:
        if interval["reason"] is not None:
            continue
        a, b = interval["start_ms"], interval["end_ms"]
        inside = cuts[bisect_right(cuts, a) : bisect_left(cuts, b)]
        bins.extend(pairwise([a, *inside, b]))
    ends = [b for _, b in bins]
    groups = defaultdict(list)
    for item in sorted(clip["events"], key=lambda e: (e["start_ms"], e["end_ms"], e["id"])):
        start, end, brand = item["start_ms"], item["end_ms"], item["brand_id"]
        i = bisect_right(ends, start)
        while i < len(bins) and bins[i][0] < end:
            budget[0] -= 1
            require(budget[0] >= 0, "人工事件与时间边界交点过多，请分时段核对")
            a, b = max(start, bins[i][0]), min(end, bins[i][1])
            group = groups[brand, i]
            if not group or group[-1]["end_ms"] < a:
                group.append(
                    {
                        "clip_id": clip["id"],
                        "brand_id": brand,
                        "start_ms": a,
                        "end_ms": b,
                        "event_ids": [],
                    }
                )
            group[-1]["end_ms"] = max(group[-1]["end_ms"], b)
            group[-1]["event_ids"].append(item["id"])
            i += 1
    return [event for key in sorted(groups) for event in groups[key]]


def _score(broadcast, observations, manual, rules, min_iou, measured, negative):
    report = compute(broadcast, observations, rules)
    predicted = events_from_report(report)
    eligible = [
        item for item in manual if item["end_ms"] - item["start_ms"] >= rules.min_duration_ms
    ]
    actual = [
        Event(broadcast, item["brand_id"], item["start_ms"], item["end_ms"]) for item in eligible
    ]
    result = evaluate_events(predicted, actual, min_iou=min_iou)
    result["truth"] = eligible
    result["predicted"] = [
        {
            "clip_id": part["cut_id"].split(":", 1)[0],
            "brand_id": brand["brand_id"],
            "start_ms": part["start_ms"],
            "end_ms": part["end_ms"],
            "evidence_refs": part["evidence_refs"],
        }
        for brand in report["brands"]
        for part in brand["intervals"]
    ]
    scores = {r["brand_id"]: r["equivalent_ms"] for r in report["brands"]}
    for group in result["groups"]:
        group["equivalent_ms"] = scores.get(group["brand_id"], 0.0)
    summary = result["summary"]
    summary.update(
        unknown_ms=report["unknown_ms"]
        + sum(item["end_ms"] - item["start_ms"] for item in report["filtered"]),
        measured_ms=measured,
        short_truth_count=len(manual) - len(eligible),
        short_prediction_count=len(report["short"]),
        positive_basis=(
            "positive"
            if actual
            else "verified_negative"
            if negative
            else "no_qualifying_truth"
            if manual
            else "no_positive_in_scope"
        ),
    )
    for metrics in [summary, *result["groups"]]:
        metrics["false_positives_per_hour"] = metrics["fp"] * 3_600_000 / measured
        if not metrics["truth_count"]:
            metrics.update(precision=None, recall=None, f1=None)
    return result


def brand_deltas(before, after):
    """仅用于两边已明确核对同一时间范围的分析。品牌从某一边消失也保留差值。"""
    if before is None or after is None:
        return None
    a = {r["brand_id"]: r for r in before["groups"]}
    b = {r["brand_id"]: r for r in after["groups"]}
    return [
        {
            "brand_id": brand,
            **{k: b.get(brand, {}).get(k, 0) - a.get(brand, {}).get(k, 0) for k in _DELTA},
        }
        for brand in sorted(a.keys() | b.keys())
    ]


def _category(kind, clips, broadcast, rows, ends, variants, min_iou, budget):
    observations = []
    manual = []
    details = []
    excluded = Counter()
    expected = 0
    negative = True
    for clip in clips:
        expected += clip["end_ms"] - clip["start_ms"]
        windows, visible = _coverage(clip, rows, ends)
        for w in windows:
            if w["reason"] is not None:
                excluded[w["reason"]] += w["end_ms"] - w["start_ms"]
        if visible:
            negative &= clip["review"] == "no_brand"
        observations.extend(visible)
        manual.extend(_human(clip, windows, budget))
        details.append({**clip, "windows": windows})
    measured = sum(obs.end_ms - obs.start_ms for obs in observations)
    require(measured + sum(excluded.values()) == expected, "审核范围未完整分账")
    scope = "unavailable" if not measured else "fragments" if excluded else "complete"
    baseline = None
    outputs = []
    for change, rules in variants:
        metrics = (
            _score(broadcast, observations, manual, rules, min_iou, measured, negative)
            if measured
            else None
        )
        outputs.append(
            {
                "changed": change,
                "rules": asdict(rules),
                "metrics": metrics,
                "vs_baseline": brand_deltas(baseline, metrics),
            }
        )
        if change is None:
            baseline = metrics
    limits = ["incomplete_coverage"] if excluded else []
    if not measured:
        limits.append("no_comparable_time")
    elif not baseline["summary"]["truth_count"]:
        limits.append("no_positive_reference")
    return {
        "kind": kind,
        "scope": scope,
        "scope_ms": expected,
        "measured_ms": measured,
        "excluded_ms": dict(excluded),
        "clips": details,
        "scenarios": outputs,
        "limitations": limits,
    }


def evaluate_timeline(
    truth: dict, observations, *, rules: Rules, min_iou: float, changes=()
) -> dict:
    """纯计算入口，仅用于明确来源的内存观察或合成试验。真实报告请使用独立核验包入口。"""
    try:
        result = validate_truth(truth)
        variants = scenarios(rules, changes, min_iou)
        rows = tuple(observations)
        _validate_rows(rows)
        ends = [row.observation.end_ms for row in rows]
        result.update(min_iou=min_iou, source_binding="in_memory_unverified")
        for view in result["references"]:
            clips = view.pop("clips")
            groups = defaultdict(list)
            for item in clips:
                groups[item["kind"]].append(item)
            budget = [2 * MAX_INTERVALS]
            view["categories"] = [
                _category(
                    kind,
                    groups[kind],
                    result["source"]["broadcast_id"],
                    rows,
                    ends,
                    variants,
                    min_iou,
                    budget,
                )
                for kind in KINDS
                if kind in groups
            ]
        _safe(result)
        return result
    except INVALID:
        raise ConfigError("时间核对输入或单变量情景无效") from None

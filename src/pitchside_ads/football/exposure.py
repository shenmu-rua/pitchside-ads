"""以视频时间轴为准，按播出版本核算品牌露出。仅接受已确定时间边界的观察。"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from re import fullmatch

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of


def _text(*values):
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ConfigError("标识、证据引用、操作人和原因须为非空字符串")


def _span(start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ConfigError("时间须为非负整数毫秒，且结束晚于开始")


def _unit(*values):
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values):
        raise ConfigError("分数、面积占比、位置和清晰度须在 0 至 1 范围内")


def _nonnegative(value):
    return (type(value) is int and value >= 0) or (
        type(value) is float and value >= 0 and isfinite(value)
    )


@dataclass(frozen=True, slots=True)
class Candidate:
    id: str
    brand_id: str | None
    score: float
    area_ratio: float
    position: float
    clarity: float
    evidence_ref: str
    asset_id: str | None = None

    def __post_init__(self):
        _text(self.id, self.evidence_ref)
        _text(*(v for v in (self.brand_id, self.asset_id) if v is not None))
        _unit(self.score, self.area_ratio, self.position, self.clarity)


@dataclass(frozen=True, slots=True)
class Observation:
    start_ms: int
    end_ms: int
    cut_id: str
    board_visible: bool
    candidates: tuple[Candidate, ...] = ()

    def __post_init__(self):
        _span(self.start_ms, self.end_ms)
        _text(self.cut_id)
        if not isinstance(self.candidates, (list, tuple)) or not all(
            isinstance(c, Candidate) for c in self.candidates
        ):
            raise ConfigError("观察的 candidates 应为候选序列")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if type(self.board_visible) is not bool or (not self.board_visible and self.candidates):
            raise ConfigError("board_visible 须为布尔值，栏面不可见时不能有候选")


@dataclass(frozen=True, slots=True)
class Rules:
    """供试算的未校准示例。"""

    version: str = "example-v1"
    min_score: float = 0.8
    min_area_ratio: float = 0.0001
    min_clarity: float = 0.4
    min_duration_ms: int = 1000
    full_area_ratio: float = 0.01
    position_floor: float = 0.5
    clutter_penalty: float = 0.25

    def __post_init__(self):
        _text(self.version)
        _unit(
            self.min_score,
            self.min_area_ratio,
            self.min_clarity,
            self.full_area_ratio,
            self.position_floor,
        )
        if not self.full_area_ratio:
            raise ConfigError("满分面积须大于零")
        if type(self.min_duration_ms) is not int or self.min_duration_ms < 0:
            raise ConfigError("最短时长须为非负整数毫秒")
        if not _nonnegative(self.clutter_penalty):
            raise ConfigError("干扰系数须为非负有限数")


@dataclass(frozen=True, slots=True)
class Rate:
    start_ms: int
    end_ms: int
    price: str | int | float
    reference_ms: int = 30000
    currency: str = "CNY"
    source: str = ""
    scenario: bool = True

    def __post_init__(self):
        _span(self.start_ms, self.end_ms)
        _span(0, self.reference_ms)
        _text(self.currency)
        if type(self.scenario) is not bool or not isinstance(self.source, str):
            raise ConfigError("scenario 须为布尔值，source 须为文本")
        if not self.scenario and not self.source.strip():
            raise ConfigError("参考费率须提供来源")
        p = self.price
        if _nonnegative(p):
            # 将 1e-7 等数值展开为十进制文本，导出后可再按同一规则读回。
            object.__setattr__(self, "price", format(Decimal(str(p or 0)), "f"))
        elif not isinstance(p, str) or not fullmatch(r"[0-9]+(?:\.[0-9]+)?", p):
            raise ConfigError("单价须为非负十进制数")


@dataclass(frozen=True, slots=True)
class Review:
    candidate_id: str
    start_ms: int
    end_ms: int
    brand_id: str | None
    operator: str
    reason: str
    exclude: bool = False
    asset_id: str | None = None

    def __post_init__(self):
        _text(self.candidate_id, self.operator, self.reason)
        _text(*(v for v in (self.brand_id, self.asset_id) if v is not None))
        _span(self.start_ms, self.end_ms)
        if type(self.exclude) is not bool:
            raise ConfigError("exclude 须为布尔值")


def _ordered(rows, kind):
    items = list(rows)
    if not all(isinstance(x, kind) for x in items):
        raise ConfigError(f"应当传入 {kind.__name__} 对象")
    items.sort(key=lambda x: x.start_ms)
    end = 0
    for item in items:
        if item.start_ms < end:
            raise ConfigError(f"{kind.__name__} 时间区间重叠")
        end = item.end_ms
    return items


def _state(c, review, rules):
    brand, asset = c.brand_id, c.asset_id
    reasons = []
    if review:
        brand = review.brand_id
        asset = review.asset_id or (asset if brand == c.brand_id else None)
        if review.exclude:
            brand, asset = None, None
            reasons.append("excluded")
    if brand is not None:
        if not review and c.score < rules.min_score:
            reasons.append("score")
        if c.area_ratio < rules.min_area_ratio:
            reasons.append("area_ratio")
        if c.clarity < rules.min_clarity:
            reasons.append("clarity")
    status = "filtered" if reasons else "unknown" if brand is None else "candidate"
    return {"brand_id": brand, "asset_id": asset, "status": status, "reasons": reasons}


def _slices(obs, edits, rules, result):
    """只在修订的边界处分段。同一候选相接的两条修订可在同一毫秒交替。"""
    changes = defaultdict(dict)
    changes[obs.start_ms] = {}
    changes[obs.end_ms] = {}
    states = {}
    for c in sorted(obs.candidates, key=lambda x: x.id):
        if c.id in result["evidence"]:
            raise ConfigError(f"候选 ID 重复：{c.id}")
        result["evidence"][c.id] = {
            **asdict(c),
            "start_ms": obs.start_ms,
            "end_ms": obs.end_ms,
            "cut_id": obs.cut_id,
        }
        states[c.id] = original = _state(c, None, rules)
        for edit in _ordered(edits.pop(c.id, ()), Review):
            if edit.start_ms < obs.start_ms or edit.end_ms > obs.end_ms:
                raise ConfigError(f"复核超出候选时间：{c.id}")
            after = _state(c, edit, rules)
            result["reviews"].append({**asdict(edit), "before": original, "after": after})
            changes[edit.start_ms][c.id] = after
            changes[edit.end_ms][c.id] = original
    for start, end in pairwise(sorted(changes)):
        states.update(changes[start])
        yield start, end, states


def _classify(obs, start, end, states, result):
    groups = defaultdict(list)
    unknown, empty = False, True
    for cid, state in states.items():
        c = result["evidence"][cid]
        if "excluded" not in state["reasons"]:
            empty = False
        if state["status"] == "candidate":
            groups[state["brand_id"]].append(c)
        else:
            unknown |= state["status"] == "unknown"
            result[state["status"]].append(
                {
                    **state,
                    "candidate_id": cid,
                    "start_ms": start,
                    "end_ms": end,
                    "cut_id": obs.cut_id,
                    "evidence_ref": c["evidence_ref"],
                }
            )
    if unknown:
        result["unknown_ms"] += end - start
    if empty and obs.board_visible:
        result["empty_board_ms"] += end - start
    return groups


def _exact(value):
    return Fraction(str(value))


def _segment(start, end, candidates, states, rules, clutter):
    floor = _exact(rules.position_floor)
    full = _exact(rules.full_area_ratio)

    def quality(c):
        size = min(1, _exact(c["area_ratio"]) / full)
        position = floor + (1 - floor) * _exact(c["position"])
        clarity = _exact(c["clarity"])
        return size * position * clarity * clutter, size, position, clarity

    # 候选已按 ID 升序排列，同分时 max 选中第一个。禁止拼接不同候选的最好分项。
    q, winner = max(((quality(c), c) for c in candidates), key=lambda pair: pair[0][0])
    value, size, position, clarity = q
    return {
        "start_ms": start,
        "end_ms": end,
        "candidate_ids": [c["id"] for c in candidates],
        "candidate_id": winner["id"],
        "asset_id": states[winner["id"]]["asset_id"],
        "evidence_ref": winner["evidence_ref"],
        "quality": float(value),
        "quality_fraction": str(value),
        "charges": [],
        "weights": {
            "area": float(size),
            "position": float(position),
            "clarity": float(clarity),
            "clutter": float(clutter),
        },
    }


def _append(intervals, brand, cut, segment):
    start = segment["start_ms"]
    if not intervals or intervals[-1]["end_ms"] != start or intervals[-1]["cut_id"] != cut:
        intervals.append({"brand_id": brand, "cut_id": cut, "start_ms": start, "segments": []})
    intervals[-1]["end_ms"] = segment["end_ms"]
    intervals[-1]["segments"].append(segment)


def _money(value):
    cents, remainder = divmod(value.numerator * 100, value.denominator)
    cents += int(2 * remainder >= value.denominator)
    return f"{cents // 100}.{cents % 100:02d}"


def _valuation(intervals, duration, rates, ends):
    total, priced, contexts = Fraction(), 0, set()
    for interval in intervals:
        for segment in interval["segments"]:
            i = bisect_right(ends, segment["start_ms"])
            while i < len(rates) and rates[i].start_ms < segment["end_ms"]:
                rate = rates[i]
                a = max(segment["start_ms"], rate.start_ms)
                b = min(segment["end_ms"], rate.end_ms)
                segment["charges"].append({"start_ms": a, "end_ms": b, "rate_index": i})
                contexts.add((rate.scenario, rate.currency, rate.source))
                priced += b - a
                total += (
                    Fraction(segment["quality_fraction"])
                    * (b - a)
                    * _exact(rate.price)
                    / rate.reference_ms
                )
                i += 1
    currency = amount = None
    if not priced:
        kind = "none"
    elif priced < duration:
        kind = "partial"
    elif len(contexts) != 1:
        kind = "mixed"
    else:
        ((scenario, currency, _),) = contexts
        kind = "scenario" if scenario else "reference"
        amount = _money(total)
    return {"kind": kind, "amount": amount, "currency": currency, "priced_ms": priced}


def segment_values(report: dict) -> dict:
    """Per-observation display only. Brand totals retain the original exact rounding."""
    rates = [Rate(**r) for r in report.get("rates", [])]
    ends = [r.end_ms for r in rates]
    values = {}
    for brand in report.get("brands", []):
        for interval in brand.get("intervals", []):
            for segment in interval.get("segments", []):
                if "quality_fraction" not in segment:
                    continue
                ms = segment["end_ms"] - segment["start_ms"]
                key = segment["candidate_id"]
                values[key] = {
                    "equivalent_ms": float(Fraction(segment["quality_fraction"]) * ms),
                    "valuation": _valuation(
                        [{"segments": [dict(segment, charges=[])]}], ms, rates, ends
                    ),
                }
    return values


def _summarize(timeline, rules, rates, result):
    coverage = []
    ends = [r.end_ms for r in rates]
    for brand, intervals in sorted(timeline.items()):
        valid, duration, equivalent = [], 0, Fraction()
        for row in intervals:
            length = row["end_ms"] - row["start_ms"]
            refs = dict.fromkeys(
                result["evidence"][cid]["evidence_ref"]
                for segment in row["segments"]
                for cid in segment["candidate_ids"]
            )
            weighted = sum(
                Fraction(s["quality_fraction"]) * (s["end_ms"] - s["start_ms"])
                for s in row["segments"]
            )
            row.update(duration_ms=length, equivalent_ms=float(weighted), evidence_refs=list(refs))
            if length < rules.min_duration_ms:
                result["short"].append(row)
                continue
            coverage.append((row["start_ms"], row["end_ms"]))
            valid.append(row)
            duration += length
            equivalent += weighted
        if valid:
            result["brands"].append(
                {
                    "brand_id": brand,
                    "duration_ms": duration,
                    "count": len(valid),
                    "equivalent_ms": float(equivalent),
                    "intervals": valid,
                    "valuation": _valuation(valid, duration, rates, ends),
                }
            )
    # 多个品牌同屏时，只计算一次有效画面时长。
    covered = 0
    for start, end in sorted(coverage):
        result["known_ms"] += max(0, end - max(start, covered))
        covered = max(covered, end)


def compute(
    video_id: str,
    observations: Iterable[Observation],
    rules: Rules,
    *,
    rates: Iterable[Rate] = (),
    reviews: Iterable[Review] = (),
) -> dict:
    """按原始观察和完整复核集重算。结果仅含 JSON 值，无模型或文件操作。"""
    _text(video_id)
    if not isinstance(rules, Rules):
        raise ConfigError("请指定一组 Rules")
    prices = _ordered(rates, Rate)
    edits = defaultdict(list)
    for review in reviews:
        if not isinstance(review, Review):
            raise ConfigError("请传入 Review 对象")
        edits[review.candidate_id].append(review)
    result = {
        "schema": "football-exposure-v1",
        "video_id": video_id,
        "observed_ms": 0,
        "board_visible_ms": 0,
        "empty_board_ms": 0,
        "known_ms": 0,
        "unknown_ms": 0,
        "rules": asdict(rules),
        "rates": [asdict(r) for r in prices],
        "evidence": {},
        "reviews": [],
        "unknown": [],
        "filtered": [],
        "short": [],
        "brands": [],
    }
    result["rules_fp"] = fingerprint_of(result["rules"])
    result["rates_fp"] = fingerprint_of(result["rates"])
    timeline = defaultdict(list)
    for obs in _ordered(observations, Observation):
        result["observed_ms"] += obs.end_ms - obs.start_ms
        if obs.board_visible:
            result["board_visible_ms"] += obs.end_ms - obs.start_ms
        for start, end, states in _slices(obs, edits, rules, result):
            groups = _classify(obs, start, end, states, result)
            if not groups:
                continue
            clutter = 1 / (1 + _exact(rules.clutter_penalty) * (len(groups) - 1))
            for brand, candidates in groups.items():
                segment = _segment(start, end, candidates, states, rules, clutter)
                _append(timeline[brand], brand, obs.cut_id, segment)
    if edits:
        raise ConfigError(f"复核引用了不存在的候选：{next(iter(edits))}")
    _summarize(timeline, rules, prices, result)
    return result

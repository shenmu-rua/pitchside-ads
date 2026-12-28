"""自造整数毫秒区间和独立手算对照。不读取任何比赛或任务。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from random import Random

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.event_study import TimedObservation, evaluate_timeline
from pitchside_ads.football.event_truth import sheet_digest, validate_truth
from pitchside_ads.football.exposure import Candidate, Observation, Rules


def _event(name, start, end, brand="A", placement="left"):
    return dict(
        id=name,
        start_ms=start,
        end_ms=end,
        brand_id=brand,
        placement_id=placement,
        occlusion="clear",
    )


def _clip(start, end, *events, kind="play", review=None, cuts=()):
    return dict(
        id=f"c-{start}",
        kind=kind,
        start_ms=start,
        end_ms=end,
        review=review or ("complete" if events else "no_brand"),
        cuts_ms=list(cuts),
        events=list(events),
    )


def _truth(*clips):
    return {
        "schema": "football-event-truth-v1",
        "source": {
            "broadcast_id": "air-1",
            "match_id": "game-1",
            "source_sha256": "d" * 64,
            "time_base": "opencv_pos_msec",
            "start_ms": clips[0]["start_ms"],
            "end_ms": clips[-1]["end_ms"],
        },
        "protocol_ref": "manual-1",
        "sheets": [{"operator": "ann-a", "method": "independent", "clips": list(clips)}],
    }


def _row(start, end, *brands, cut="x", quality=1, score=1, exclude=None, index=None):
    ix = start if index is None else index
    candidates = tuple(
        Candidate(f"f-{ix}-{j}", b, score, 0.01, 0, quality, f"frame:{ix}")
        for j, b in enumerate(brands)
    )
    return TimedObservation(ix, Observation(start, end, cut, bool(candidates), candidates), exclude)


def _run(data, rows, changes=(), min_ms=1, min_iou=0.5):
    return evaluate_timeline(
        data, rows, rules=Rules(min_duration_ms=min_ms), min_iou=min_iou, changes=list(changes)
    )


def _kind(result, name="play", ref=0):
    return next(x for x in result["references"][ref]["categories"] if x["kind"] == name)


def _metrics(result, name="play", scenario=0, ref=0):
    return _kind(result, name, ref)["scenarios"][scenario]["metrics"]


def test_variable_timestamps_overlap_union_before_minimum_and_trace_to_sources():
    truth = _truth(
        _clip(12000, 18000, _event("a", 12000, 16000), _event("b", 14000, 18000, placement="right"))
    )
    rows = [
        _row(12000, 12001, "A", index=1),
        _row(12001, 15503, "A", "A", index=39),
        _row(15503, 18000, "A", index=510),
    ]
    result = _run(truth, rows, min_ms=6000)
    assert result["mode"] == "single" and result["diagnostic_only"] is True
    assert {"single_annotation", "independence_unverified"} <= set(result["limitations"])
    stats = _metrics(result)
    assert _kind(result)["measured_ms"] == 6000
    assert stats["summary"]["predicted_ms"] == stats["summary"]["truth_ms"] == 6000
    assert (
        stats["summary"]["tp"]
        == stats["summary"]["predicted_count"]
        == stats["summary"]["truth_count"]
        == 1
    )
    assert stats["truth"][0]["event_ids"] == ["a", "b"]
    assert stats["predicted"][0]["evidence_refs"] == ["frame:1", "frame:39", "frame:510"]
    assert stats["matches"][0]["iou"] == 1.0


def test_two_brands_share_video_time_without_cancelling_wrong_brand_errors():
    data = _truth(_clip(100, 600, _event("a", 100, 600), _event("b", 100, 600, "B", "right")))
    result = _run(data, [_row(100, 600, "A", "C")])
    metrics = _metrics(result)
    assert _kind(result)["measured_ms"] == 500 and metrics["summary"]["truth_ms"] == 1000
    assert metrics["summary"]["duration_error_ms"] == 0
    assert metrics["summary"]["duration_mae_ms"] == pytest.approx(1000 / 3)
    groups = {g["brand_id"]: g for g in metrics["groups"]}
    assert groups["A"]["tp"] == 1 and groups["B"]["fn"] == 1 and groups["C"]["fp"] == 1
    assert groups["B"]["duration_error_ms"] == -500 and groups["C"]["duration_error_ms"] == 500
    assert groups["B"]["count_error"] == -1 and groups["C"]["count_error"] == 1
    assert metrics["summary"]["false_positives_per_hour"] == 7200
    assert metrics["predicted"][metrics["unmatched_predicted"][0]]["brand_id"] == "C"
    assert metrics["truth"][metrics["unmatched_truth"][0]]["brand_id"] == "B"


def test_half_open_boundaries_iou_inclusive_and_signed_errors():
    data = _truth(_clip(30, 1030, _event("a", 30, 430), _event("b", 630, 1030)))
    values = _metrics(
        _run(
            data,
            [
                _row(30, 130),
                _row(130, 330, "A"),
                _row(330, 430),
                _row(430, 630, "A"),
                _row(630, 1030),
            ],
        )
    )
    assert len(values["matches"]) == 1
    found = values["matches"][0]
    assert found["iou"] == 0.5 and found["start_error_ms"] == 100 and found["end_error_ms"] == -100
    assert found["duration_error_ms"] == -200
    assert values["summary"]["fp"] == values["summary"]["fn"] == 1


@pytest.mark.parametrize(
    "human,model,truth_count,pred_count",
    [(True, False, 2, 1), (False, True, 1, 2), (True, True, 2, 2)],
)
def test_manual_cuts_do_not_rewrite_prediction_and_model_cuts_do_not_rewrite_truth(
    human, model, truth_count, pred_count
):
    data = _truth(_clip(0, 1000, _event("a", 0, 1000), cuts=[500] if human else []))
    result = _run(data, [_row(0, 500, "A"), _row(500, 1000, "A", cut="y" if model else "x")])
    summary = _metrics(result)["summary"]
    assert summary["truth_count"] == truth_count and summary["predicted_count"] == pred_count
    assert summary["tp"] == min(pred_count, truth_count) and summary["duration_error_ms"] == 0


def test_programme_replay_insert_and_unknown_are_separate_and_never_billed():
    data = _truth(
        _clip(0, 500, _event("a", 0, 500)),
        _clip(500, 900, _event("r", 500, 900), kind="replay"),
        _clip(900, 1000, kind="insert"),
        _clip(1000, 1100, kind="missing", review="unreviewed"),
        _clip(1100, 1300, kind="unclassified", review="uncertain"),
        _clip(1300, 1500, _event("b", 1300, 1500)),
    )
    rows = [
        _row(a, b, "A")
        for a, b in [(0, 500), (500, 900), (900, 1000), (1000, 1100), (1100, 1300), (1300, 1500)]
    ]
    result = _run(data, rows)
    assert _metrics(result)["summary"]["predicted_ms"] == 700
    assert _metrics(result)["summary"]["predicted_count"] == 2
    assert _metrics(result, "replay")["summary"]["predicted_ms"] == 400
    assert _metrics(result, "insert")["summary"]["fp"] == 1
    assert _metrics(result, "missing") is None and _metrics(result, "unclassified") is None
    assert all(k not in str(result) for k in ("valuation", "charges", "rates", "amount"))
    assert "summary" not in result and "total" not in result


def test_sample_before_replay_is_not_carried_into_replay():
    data = _truth(_clip(0, 100, _event("a", 0, 100)), _clip(100, 350, kind="replay"))
    result = _run(data, [_row(0, 200, "A"), _row(200, 350)])
    assert _metrics(result)["summary"]["predicted_ms"] == 100
    assert _kind(result, "replay")["excluded_ms"] == {"pre_boundary_sample": 100}
    assert _metrics(result, "replay")["summary"]["fp"] == 0


def test_gaps_and_estimated_ends_are_not_counted_or_joined():
    data = _truth(_clip(30, 1030, _event("a", 30, 1030)))
    rows = [_row(30, 230, "A"), _row(430, 730, "A"), _row(730, 1030, "A", exclude="estimated_end")]
    result = _run(data, rows)
    kind = _kind(result)
    assert kind["scope"] == "fragments" and kind["measured_ms"] == 500
    assert kind["excluded_ms"] == {"sample_gap": 200, "estimated_end": 300}
    summary = _metrics(result)["summary"]
    assert summary["predicted_ms"] == summary["truth_ms"] == 500
    assert summary["truth_count"] == summary["predicted_count"] == 2
    assert "incomplete_coverage" in kind["limitations"]
    metrics = _metrics(_run(data, rows, min_ms=400))
    assert metrics["summary"]["predicted_ms"] == metrics["summary"]["truth_ms"] == 0
    assert metrics["summary"]["recall"] is None and metrics["summary"]["f1"] is None


@pytest.mark.parametrize(
    "bad",
    ["estimated_end", "unverified_clock", "not_searched", "incomplete_search", "missing_timestamp"],
)
def test_unusable_sample_is_not_a_zero_or_a_false_negative(bad):
    result = _run(
        _truth(_clip(100, 200, _event("a", 100, 200))), [_row(100, 200, "B", exclude=bad)]
    )
    assert _metrics(result) is None and _kind(result)["scope"] == "unavailable"
    assert _kind(result)["excluded_ms"] == {bad: 100} and _kind(result)["measured_ms"] == 0


@pytest.mark.parametrize("review", ["uncertain", "unreviewed"])
def test_unreviewed_or_uncertain_never_creates_negatives(review):
    result = _run(_truth(_clip(0, 1000, review=review)), [_row(0, 1000, "B")])
    assert _metrics(result) is None and _kind(result)["measured_ms"] == 0


@pytest.mark.parametrize("brands", [(), ("A",)])
def test_explicit_no_brand_allows_false_positive_diagnostics_only(brands):
    result = _run(_truth(_clip(0, 1000)), [_row(0, 1000, *brands)])
    summary = _metrics(result)["summary"]
    assert summary["fp"] == len(brands) and summary["false_positives_per_hour"] == 3600 * len(
        brands
    )
    assert summary["positive_basis"] == "verified_negative"
    assert all(summary[k] is None for k in ("precision", "recall", "f1", "mean_iou"))


def test_unknown_prediction_is_not_a_positive_brand_but_does_not_hide_a_miss():
    result = _run(_truth(_clip(0, 1000, _event("a", 0, 1000))), [_row(0, 1000, None)])
    row = _metrics(result)["summary"]
    assert row["unknown_ms"] == 1000 and row["fn"] == 1 and row["predicted_count"] == 0


def test_one_factor_changes_use_same_measurements_and_apply_minimum_to_both_sides():
    data = _truth(_clip(0, 1000, _event("a", 0, 1000)))
    rows = [_row(0, 1000, "A", quality=0.8, score=0.9)]
    changes = [
        {"field": "position_floor", "value": 1},
        {"field": "min_score", "value": 0.95},
        {"field": "min_duration_ms", "value": 1001},
    ]
    before = deepcopy((data, rows, changes))
    study = _run(data, rows, changes)
    assert (data, rows, changes) == before
    scenarios = _kind(study)["scenarios"]
    assert len(scenarios) == 4 and _metrics(study)["groups"][0]["equivalent_ms"] == 400
    assert scenarios[1]["vs_baseline"][0]["equivalent_ms"] == 400
    assert scenarios[1]["vs_baseline"][0]["predicted_ms"] == 0
    assert scenarios[2]["vs_baseline"][0]["predicted_ms"] == -1000
    assert scenarios[2]["metrics"]["summary"]["fn"] == 1
    assert scenarios[3]["metrics"]["summary"]["positive_basis"] == "no_qualifying_truth"
    assert scenarios[3]["vs_baseline"][0]["truth_ms"] == -1000
    assert scenarios[3]["metrics"]["summary"]["f1"] is None


def test_single_dual_and_optional_adjudication_have_separate_attribution():
    data = _truth(_clip(0, 200, _event("a", 0, 200)))
    data["sheets"].append({"operator": "ann-b", "method": "independent", "clips": [_clip(0, 200)]})
    result = _run(data, [_row(0, 200, "A")])
    assert result["mode"] == "unresolved" and len(result["references"]) == 2
    assert (
        _metrics(result, ref=0)["summary"]["tp"] == 1
        and _metrics(result, ref=1)["summary"]["fp"] == 1
    )
    data["adjudication"] = {
        "operator": "arb",
        "reason": "按独立录像逐帧复核",
        "sheet_sha256": [sheet_digest(data, s) for s in data["sheets"]],
        "clips": [_clip(0, 200, _event("c", 0, 190))],
    }
    result = _run(data, [_row(0, 200, "A")])
    assert result["mode"] == "adjudicated" and len(result["references"]) == 3
    assert (
        result["references"][2]["operator"] == "arb"
        and result["adjudication"]["reason"] == "按独立录像逐帧复核"
    )
    assert _metrics(result, ref=2)["summary"]["duration_error_ms"] == 10
    assert result["diagnostic_only"] and "independence_unverified" in result["limitations"]
    data["sheets"][0]["clips"][0]["events"][0]["end_ms"] -= 1
    with pytest.raises(ConfigError):
        validate_truth(data)


@pytest.mark.parametrize(
    "change",
    [
        "clip-gap",
        "clip-overlap",
        "invalid-origin",
        "invalid-timebase",
        "invalid-sha",
        "invalid-brand",
        "duplicate-event",
        "duplicate-clip",
        "outside",
        "same-placement",
        "invalid-occlusion",
        "invalid-operator",
        "empty-complete",
        "negative-with-events",
        "missing-complete",
        "invalid-kind",
        "invalid-cut",
        "duplicate-cut",
        "extra-field",
        "extra-source",
        "bool-time",
        "repeat-operator",
        "same-arb",
        "arb-no-basis",
        "arb-no-reason",
        "no-sheets",
        "third-sheet",
        "no-declared-method",
    ],
)
def test_bad_coverage_ambiguous_truth_or_unbound_arbitration_rejected(change):
    data = _truth(_clip(0, 500, _event("a", 0, 200)), _clip(500, 900, kind="replay"))
    sheets = data["sheets"]
    sheet = sheets[0]
    first, second = sheet["clips"]
    event = first["events"][0]
    if change == "clip-gap":
        second["start_ms"] += 1
    if change == "clip-overlap":
        second["start_ms"] -= 1
    if change == "invalid-origin":
        data["source"]["start_ms"] += 1
    if change == "invalid-timebase":
        data["source"]["time_base"] = "arrival_monotonic"
    if change == "invalid-sha":
        data["source"]["source_sha256"] = "123"
    if change == "invalid-brand":
        event["brand_id"] = ""
    if change == "duplicate-event":
        first["events"].append(_event("a", 300, 400))
    if change == "duplicate-clip":
        second["id"] = first["id"]
    if change == "outside":
        event["end_ms"] = 501
    if change == "same-placement":
        first["events"].append(_event("b", 100, 300, "B"))
    if change == "invalid-occlusion":
        event["occlusion"] = "glitch"
    if change == "invalid-operator":
        sheet["operator"] = "../who"
    if change == "empty-complete":
        first["events"] = []
    if change == "negative-with-events":
        first["review"] = "no_brand"
    if change == "missing-complete":
        first["kind"] = "missing"
    if change == "invalid-kind":
        first["kind"] = "summary"
    if change == "invalid-cut":
        first["cuts_ms"] = [0]
    if change == "duplicate-cut":
        first["cuts_ms"] = [200, 200]
    if change == "extra-field":
        event["candidate_id"] = "derived-from-model"
    if change == "extra-source":
        data["source"]["model"] = "leak"
    if change == "bool-time":
        event["start_ms"] = False
    if change == "repeat-operator":
        sheets.append(deepcopy(sheet))
    if change == "no-sheets":
        data["sheets"] = []
    if change == "third-sheet":
        sheets.extend({**sheet, "operator": x} for x in ("b", "c"))
    if change == "no-declared-method":
        del sheet["method"]
    if change in ("same-arb", "arb-no-basis", "arb-no-reason"):
        sheets.append({**sheet, "operator": "ann-b"})
        data["adjudication"] = {
            "operator": sheet["operator"] if change == "same-arb" else "arb",
            "reason": "" if change == "arb-no-reason" else "重看原录像",
            "sheet_sha256": []
            if change == "arb-no-basis"
            else [sheet_digest(data, s) for s in sheets],
            "clips": sheet["clips"],
        }
    with pytest.raises(ConfigError):
        validate_truth(data)


@pytest.mark.parametrize(
    "change",
    [
        [{"field": "version", "value": "new"}],
        [{"field": "price", "value": 3}],
        [{"field": "min_clarity", "value": 0.4}],
        [{"field": "min_area_ratio", "value": True}],
        [{"field": "min_duration_ms", "value": 0.01}],
        [{"field": "min_score", "value": 0.7, "extra": True}],
        [{"field": "min_clarity", "value": 0.5}] * 2,
        [{"field": "clutter_penalty", "value": float("inf")}],
    ],
)
def test_rule_changes_are_typed_unique_and_not_prices(change):
    with pytest.raises(ConfigError):
        _run(_truth(_clip(0, 200)), [_row(0, 200)], changes=change)


@pytest.mark.parametrize(
    "mode", ["index", "span", "duplicate", "untyped", "order", "reason", "bad-threshold"]
)
def test_inputs_are_sequential_and_bad_threshold_is_not_hidden_by_empty_coverage(mode):
    a, b = _row(0, 100, "A"), _row(100, 200, "A")
    if mode == "index":
        b = replace(b, frame_index=a.frame_index)
    if mode == "span":
        b = replace(b, observation=replace(b.observation, start_ms=99))
    if mode == "duplicate":
        b = replace(b, observation=replace(b.observation, candidates=a.observation.candidates))
    if mode == "untyped":
        b = object()
    if mode == "order":
        a, b = b, a
    if mode == "reason":
        b = replace(b, unavailable="other")
    with pytest.raises(ConfigError):
        _run(
            _truth(_clip(0, 200, review="unreviewed")),
            [a, b],
            min_iou=0 if mode == "bad-threshold" else 0.5,
        )


def test_small_random_intervals_against_independent_millisecond_union_and_cut_counter():
    rng = Random(88)
    for _ in range(96):
        end = 32
        spans = []
        for i in range(10):
            start = rng.randrange(end)
            spans.append(
                _event(f"e-{i}", start, rng.randrange(start + 1, end + 1), placement=f"s-{i}")
            )
        cuts = sorted(rng.sample(range(1, end), 4))
        minimum = rng.randint(1, 9)
        marks = [any(s["start_ms"] <= t < s["end_ms"] for s in spans) for t in range(end)]
        lengths = []
        current = 0
        for t, marked in enumerate(marks):
            if (t in cuts or not marked) and current:
                lengths.append(current)
                current = 0
            current += int(marked)
        if current:
            lengths.append(current)
        expected = [n for n in lengths if n >= minimum]
        summary = _metrics(
            _run(_truth(_clip(0, end, *spans, cuts=cuts)), [_row(0, end)], min_ms=minimum)
        )["summary"]
        assert summary["truth_ms"] == sum(expected)
        assert summary["truth_count"] == len(expected)

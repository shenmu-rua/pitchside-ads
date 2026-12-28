"""合成候选与时间区间，含穷举匹配基准。"""

import json
import random
from dataclasses import asdict
from fractions import Fraction

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.exposure import Candidate, Observation, Rules
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.tracks import Event, TrackCandidate, events_from_report


def stage(name, **options):
    return STAGES.get(name)(**STAGES.check_params(name, options, where="test"))


def logo(cid="a", brand="A", x=0, quality=0.8):
    return TrackCandidate(cid, brand, (x, 2, x + 12, 2, x + 12, 8, x, 8), quality)


def event(a, b, brand="A", video="v"):
    return Event(video, brand, a, b)


@pytest.fixture
def tracker():
    pytest.importorskip("cv2")
    return stage("brand-tracks")


@pytest.mark.parametrize("name", ["brand-tracks", "event-eval"])
@pytest.mark.parametrize("value", [0, float("nan"), 1.01, True])
def test_invalid_thresholds(name, value):
    with pytest.raises(ConfigError):
        stage(name, min_iou=value)


def test_representatives_do_not_stitch_best_components(tracker):
    items = [logo("b", x=40), logo("a"), logo("c", quality=0.3), logo("d", "B"), logo("f", None)]
    a, b = tracker(0, 100, "one", items)
    assert [a.brand_id, b.brand_id] == ["A", "B"]
    assert a.candidate_id == "a" and a.candidate_ids == ("a", "b", "c")
    assert a.association_iou is None and a.track_id != b.track_id
    (next_a,) = tracker(100, 200, "one", [logo("g", x=2)])
    assert next_a.track_id == a.track_id and next_a.association_iou == pytest.approx(10 / 14)
    (far,) = tracker(200, 300, "one", [logo("h", x=28)])
    assert far.track_id != a.track_id and far.association_iou == 0
    assert asdict(far)["candidate_id"] == "h"


def test_discontinuity_unknown_and_reappearance(tracker):
    seen = []
    for start, cut, items in [
        (0, 0, [logo()]),
        (100, 1, [logo()]),
        (240, 1, [logo()]),
        (340, 1, [logo("x", None)]),
        (440, 1, [logo()]),
        (540, 1, []),
        (640, 1, [logo()]),
        (740, 1, [logo("b", "B")]),
        (840, 1, [logo()]),
    ]:
        result = tracker(start, start + 100, cut, items)
        if items and items[0].brand_id:
            (row,) = result
            assert row.association_iou is None
            seen.append(row.track_id)
        else:
            assert not result
    assert seen == list(range(1, 8))


def test_crossing_rotated_quads_not_linked_by_bounds(tracker):
    a = TrackCandidate("a", "A", (1, 2, 3, 2, 11, 12, 9, 12), 1)
    b = TrackCandidate("b", "A", (9, 2, 11, 2, 3, 12, 1, 12), 1)
    (one,) = tracker(0, 100, "c", [a])
    (two,) = tracker(100, 200, "c", [b])
    assert one.track_id != two.track_id and 0 < two.association_iou < 0.25


def test_invalid_sample_does_not_damage_track(tracker):
    (first,) = tracker(0, 200, 0, [logo()])
    for a, b, cut, items in [
        (100, 300, 0, [logo()]),
        (200, 200, 0, []),
        (200, 400, "", []),
        (200, 400, True, []),
        (200, 400, 0, [logo(), logo()]),
        (200, 400, 0, [TrackCandidate("x", "A", (0,) * 8, 0)]),
    ]:
        with pytest.raises(ConfigError):
            tracker(a, b, cut, items)
    (second,) = tracker(200, 300, 0, [logo("ok")])
    assert second.track_id == first.track_id


def test_events_from_report_keep_cuts_and_exclude_short():
    def obs(a, b, cut):
        return Observation(a, b, str(cut), True, (Candidate(str(a), "A", 1, 0.1, 1, 1, "frame"),))

    report = STAGES.get("exposure")()(
        "v", [obs(0, 1000, 0), obs(1000, 2000, 1), obs(2200, 2300, 2)], Rules(min_duration_ms=500)
    )
    assert events_from_report(report) == (event(0, 1000), event(1000, 2000))
    with pytest.raises(ConfigError):
        events_from_report({})


def test_reassignment_avoids_greedy_missed_event():
    result = stage("event-eval", min_iou=0.2)(
        [event(1, 12), event(0, 7)], [event(0, 10), event(8, 20)]
    )
    assert [(m["predicted_index"], m["truth_index"]) for m in result["matches"]] == [(0, 1), (1, 0)]
    assert result["summary"]["tp"] == 2 and result["summary"]["f1"] == 1
    assert result["matches"][0]["start_error_ms"] == -7
    assert result["matches"][0]["end_error_ms"] == -8
    assert result["matches"][0]["duration_error_ms"] == -1


def test_duplicates_are_false_positives_but_duration_is_union():
    result = stage("event-eval")([event(0, 60), event(0, 100), event(100, 200)], [event(0, 100)])
    assert result["matches"][0]["predicted_index"] == 1
    assert result["unmatched_predicted"] == [0, 2]
    summary = result["summary"]
    assert summary["tp"] == 1 and summary["fp"] == 2 and summary["fn"] == 0
    assert summary["predicted_ms"] == 200 and summary["duration_mae_ms"] == 100
    assert summary["count_error"] == summary["count_mae"] == 2


def test_groups_do_not_cross_brand_or_video_and_do_not_cancel_absolute_error():
    result = stage("event-eval")(
        [event(0, 100), event(0, 100, "B")],
        [event(0, 100), event(0, 100, "B", "other")],
    )
    s = result["summary"]
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["precision"] == s["recall"] == s["f1"] == 0.5
    assert s["count_error"] == s["duration_error_ms"] == 0
    assert s["count_mae"] == pytest.approx(2 / 3)
    assert s["duration_mae_ms"] == pytest.approx(200 / 3)
    assert result["unmatched_predicted"] == result["unmatched_truth"] == [1]


def test_touching_disjoint_exact_threshold_and_empty_inputs():
    run = stage("event-eval")
    assert run([event(0, 1)], [event(1, 2)])["summary"]["tp"] == 0
    assert run([event(0, 1)], [event(0, 2)])["summary"]["tp"] == 1
    empty = run([], [])["summary"]
    assert empty["f1"] is empty["precision"] is empty["recall"] is empty["duration_mae_ms"] is None
    assert run([event(0, 10)], [])["summary"]["recall"] is None
    assert run([], [event(0, 10)])["summary"]["precision"] is None
    with pytest.raises(ConfigError):
        run(["bad"], [])
    with pytest.raises(ConfigError):
        event(1, 1)


def optimum(predicted, truth, threshold):
    # 穷举每个预测不匹配或选择一条尚未使用的真值。独立计算 IoU。
    def search(i, used):
        if i == len(predicted):
            return 0, Fraction(0)
        best = search(i + 1, used)
        a = predicted[i]
        for j, b in enumerate(truth):
            if j in used:
                continue
            common = max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))
            score = Fraction(common, a.end_ms - a.start_ms + b.end_ms - b.start_ms - common)
            if score >= threshold:
                count, weight = search(i + 1, used | {j})
                best = max(best, (count + 1, weight + score))
        return best

    return search(0, set())


def test_random_overlap_graphs_against_exhaustive_assignment():
    rng = random.Random(137)

    def sample():
        a = rng.randrange(15)
        return event(a, a + rng.randint(1, 15))

    for _ in range(140):
        pred = [sample() for _ in range(rng.randrange(6))]
        truth = [sample() for _ in range(rng.randrange(6))]
        threshold = rng.choice([0.05, 0.25, 0.5, 1.0])
        expected = optimum(pred, truth, Fraction(str(threshold)))
        result = stage("event-eval", min_iou=threshold)(iter(pred), iter(truth))
        json.dumps(result, allow_nan=False)
        matches = result["matches"]
        assert len(matches) == expected[0]
        assert sum(m["iou"] for m in matches) == pytest.approx(float(expected[1]))
        for key in ("predicted_index", "truth_index"):
            assert len({m[key] for m in matches}) == len(matches)
        union = set().union(*(range(s.start_ms, s.end_ms) for s in pred))
        assert result["summary"]["predicted_ms"] == len(union)

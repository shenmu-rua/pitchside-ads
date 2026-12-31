"""手算验收只验证时间与估值算法，不依赖真实视频和模型。"""

import json
from dataclasses import replace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.football.exposure import Candidate, Observation, Rate, Review, Rules
from pitchside_ads.football.registry import STAGES


def _candidate(key, brand="A", **kwargs):
    return replace(Candidate(key, brand, 0.9, 0.01, 1, 1, f"frame:{key}"), **kwargs)


def _obs(start, end, *candidates, cut="1"):
    return Observation(start, end, cut, True, candidates)


def _run(*observations, rules=None, **kwargs):
    stage = STAGES.get("exposure")()
    return stage("broadcast", observations, rules or Rules(), **kwargs)


def test_discovery_rules_and_empty_input():
    assert STAGES.check_params("exposure", {}, where="test") == {}
    with pytest.raises(ConfigError):
        STAGES.check_params("exposure", {"score": 0}, where="test")
    report = _run()
    assert report["brands"] == [] and report["observed_ms"] == 0
    assert report["rules"]["version"] == "example-v1"
    assert report["rules_fp"] == fingerprint_of(report["rules"])
    assert report["rates_fp"] == fingerprint_of([])
    assert _run(rules=Rules(min_score=0.2))["rules_fp"] != report["rules_fp"]


def test_hand_calculation_and_sensitivity():
    from pitchside_ads.football.exposure import segment_values

    a, b = _candidate("a", clarity=0.4), _candidate("b", clarity=0.8)
    first, second = _obs(0, 20000, a), _obs(20000, 30000, b)
    rate = Rate(0, 30000, "3000")
    result = _run(second, first, rates=[rate])
    snapshot = json.dumps(result)
    values = segment_values(result)
    assert values["a"]["equivalent_ms"] == values["b"]["equivalent_ms"] == 8000
    assert values["a"]["valuation"]["amount"] == "800.00"
    assert json.dumps(result) == snapshot
    assert segment_values(_run(first))["a"]["valuation"]["amount"] is None
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["rates_fp"] == fingerprint_of(result["rates"])
    (brand,) = result["brands"]
    assert (brand["duration_ms"], brand["count"], brand["equivalent_ms"]) == (30000, 1, 16000)
    assert brand["valuation"] == {
        "kind": "scenario",
        "amount": "1600.00",
        "currency": "CNY",
        "priced_ms": 30000,
    }
    doubled = _run(first, second, rates=[replace(rate, price=6000)])
    assert doubled["rates_fp"] != result["rates_fp"]
    assert doubled["brands"][0]["valuation"]["amount"] == "3200.00"
    assert doubled["brands"][0]["equivalent_ms"] == 16000


def test_same_brand_union_chooses_one_complete_product():
    left = _candidate("l", clarity=0.6, score=0.8)
    right = _candidate("r", area_ratio=0.005, score=1)
    rows = (
        _obs(12000, 14000, left),
        _obs(14000, 16000, replace(right, id="r2"), replace(left, id="l2")),
        _obs(16000, 18000, right),
    )
    report = _run(*rows)
    (brand,) = report["brands"]
    assert (brand["duration_ms"], brand["count"], brand["equivalent_ms"]) == (6000, 1, 3400)
    (interval,) = brand["intervals"]
    assert interval["evidence_refs"] == ["frame:l", "frame:r"]
    middle = interval["segments"][1]
    assert middle["candidate_id"] == "l2" and middle["candidate_ids"] == ["l2", "r2"]
    assert middle["quality_fraction"] == "3/5"
    assert brand["valuation"]["kind"] == "none" and brand["valuation"]["amount"] is None
    assert report["known_ms"] == 6000


def test_ties_and_clutter_use_distinct_visible_brands():
    a, b, c, d = (
        _candidate("a"),
        _candidate("b"),
        _candidate("c", "B", position=0),
        _candidate("d", None),
    )
    obs = _obs(0, 1000, b, c, a, d)
    result = _run(obs)
    assert result == _run(_obs(0, 1000, d, a, b, c))
    assert result["known_ms"] == result["unknown_ms"] == 1000
    assert [r["equivalent_ms"] for r in result["brands"]] == [800, 400]
    first = result["brands"][0]["intervals"][0]["segments"][0]
    assert first["candidate_id"] == "a"
    assert first["weights"] == {"area": 1, "position": 1, "clarity": 1, "clutter": 0.8}
    no_penalty = _run(obs, rules=Rules(clutter_penalty=0))
    assert [r["equivalent_ms"] for r in no_penalty["brands"]] == [1000, 500]


def test_breaks_empty_unknown_filtered_and_short_are_distinct():
    report = _run(
        Observation(0, 100, "1", False),
        _obs(100, 200),
        _obs(200, 600, _candidate("u", None), _candidate("v", None)),
        _obs(600, 900, _candidate("x", score=0.7, clarity=0.3, area_ratio=0)),
        _obs(900, 1500, _candidate("a")),
        _obs(1500, 2100, _candidate("b"), cut="2"),
        _obs(2101, 2701, _candidate("c"), cut="2"),
    )
    assert report["observed_ms"] == 2700 and report["board_visible_ms"] == 2600
    assert report["empty_board_ms"] == 100 and report["unknown_ms"] == 400
    assert report["known_ms"] == 0 and not report["brands"]
    assert len(report["unknown"]) == 2
    assert report["filtered"][0]["reasons"] == ["score", "area_ratio", "clarity"]
    assert [s["duration_ms"] for s in report["short"]] == [600, 600, 600]


def test_frequency_survives_rate_boundaries_and_sampling():
    rates = [
        Rate(700, 3000, 60, scenario=False, source="table"),
        Rate(0, 700, 30, scenario=False, source="table"),
    ]
    for step in (100, 375, 1000, 3000):
        rows = [_obs(i, i + step, _candidate(str(i))) for i in range(0, 3000, step)]
        brand = _run(*rows, rates=rates)["brands"][0]
        assert (brand["duration_ms"], brand["count"], brand["equivalent_ms"]) == (3000, 1, 3000)
        assert brand["valuation"] == {
            "kind": "reference",
            "amount": "5.30",
            "currency": "CNY",
            "priced_ms": 3000,
        }
    assert brand["intervals"][0]["segments"][0]["charges"] == [
        {"start_ms": 0, "end_ms": 700, "rate_index": 0},
        {"start_ms": 700, "end_ms": 3000, "rate_index": 1},
    ]


def test_rate_and_rules_json_round_trip():
    obs = _obs(0, 1000, _candidate("a"))
    original = _run(obs, rates=[Rate(0, 500, 1e-7), Rate(500, 1000, -0.0)])
    saved = json.loads(json.dumps(original, allow_nan=False))
    replay = _run(obs, rules=Rules(**saved["rules"]), rates=[Rate(**r) for r in saved["rates"]])
    assert replay == original


def test_short_brand_is_visible_clutter_but_gets_no_charge():
    intro = _obs(0, 200, _candidate("a"), _candidate("b", "B"))
    tail = _obs(200, 1000, _candidate("c"))
    report = _run(intro, tail, rates=[Rate(0, 1000, "3000")])
    (brand,) = report["brands"]
    assert brand["equivalent_ms"] == 960
    assert report["short"][0]["segments"][0]["charges"] == []
    assert brand["valuation"]["amount"] == "96.00"


def test_cents_round_half_up_only_after_summing():
    rows = [_obs(i, i + 100, _candidate(str(i))) for i in range(0, 1000, 100)]
    for price, amount in [("0.15", "0.01"), ("0.1499999999999999999", "0.00"), ("0.45", "0.02")]:
        assert (
            _run(*rows, rates=[Rate(0, 1000, price)])["brands"][0]["valuation"]["amount"] == amount
        )


@pytest.mark.parametrize(
    ("rate", "kind", "priced_ms"),
    [
        (Rate(1000, 2000, 1), "partial", 500),
        (Rate(750, 1000, 1), "partial", 750),
        (Rate(500, 1000, 1, currency="EUR"), "mixed", 1000),
        (Rate(500, 1000, 1, source="other"), "mixed", 1000),
        (Rate(500, 1000, 1, scenario=False, source="table"), "mixed", 1000),
    ],
)
def test_no_total_without_comparable_coverage(rate, kind, priced_ms):
    result = _run(_obs(0, 1000, _candidate("a")), rates=[Rate(0, 500, 1, source="table"), rate])
    value = result["brands"][0]["valuation"]
    assert value == {"kind": kind, "priced_ms": priced_ms, "amount": None, "currency": None}


def test_partial_review_recomputes_clutter_and_keeps_raw_evidence():
    obs = _obs(0, 3000, _candidate("a", asset_id="logo"), _candidate("b", "B"))
    changes = [
        Review("a", 0, 500, None, "R", "左端删除", exclude=True),
        Review("a", 500, 2000, "B", "R", "同品牌"),
        Review("a", 2000, 3000, None, "R", "暂无法确认"),
    ]
    before = _run(obs)
    result = _run(obs, reviews=changes, rates=[Rate(0, 3000, 3000)])
    assert before["evidence"] == result["evidence"] and before == _run(obs)
    assert result == _run(obs, reviews=reversed(changes), rates=[Rate(0, 3000, 3000)])
    assert [r["equivalent_ms"] for r in before["brands"]] == [2400, 2400]
    (brand,) = result["brands"]
    assert (brand["brand_id"], brand["count"], brand["equivalent_ms"]) == ("B", 1, 3000)
    assert brand["valuation"]["amount"] == "300.00"
    assert result["unknown_ms"] == 1000 and result["filtered"][0]["reasons"] == ["excluded"]
    edit = result["reviews"][1]
    assert edit["before"]["asset_id"] == "logo" and edit["after"]["asset_id"] is None
    assert edit["operator"] == "R" and edit["reason"] == "同品牌"


def test_manual_confirmation_waives_score_only_and_can_trim_both_ends():
    obs = _obs(0, 3000, _candidate("a", None, score=0.01))
    edits = [
        Review("a", 0, 1000, None, "R", "trim", exclude=True),
        Review("a", 1000, 2000, "A", "R", "verified", asset_id="logo"),
        Review("a", 2000, 3000, None, "R", "trim", exclude=True),
    ]
    result = _run(obs, reviews=edits)
    (row,) = result["brands"][0]["intervals"]
    assert (row["start_ms"], row["end_ms"], row["segments"][0]["asset_id"]) == (1000, 2000, "logo")
    assert result["empty_board_ms"] == 2000 and result["unknown_ms"] == 0
    short = _run(obs, reviews=edits, rules=Rules(min_duration_ms=1001))
    assert not short["brands"] and len(short["short"]) == 1
    poor = _run(
        _obs(0, 3000, _candidate("a", score=0.01, clarity=0.1, area_ratio=0)), reviews=[edits[1]]
    )
    assert not poor["brands"] and poor["filtered"][1]["reasons"] == ["area_ratio", "clarity"]


@pytest.mark.parametrize(
    "bad",
    [
        lambda: _obs(True, 2),
        lambda: _obs(2, 2),
        lambda: _obs(0, 1, cut=""),
        lambda: Observation(0, 1, "1", False, (_candidate("x"),)),
        lambda: _candidate(""),
        lambda: _candidate("a", score=float("nan")),
        lambda: _candidate("a", position=True),
        lambda: _candidate("a", clarity=1.01),
        lambda: Rules(min_duration_ms=False),
        lambda: Rules(full_area_ratio=0),
        lambda: Rules(clutter_penalty=float("inf")),
        lambda: Rate(0, 100, 1, scenario=False),
        lambda: Rate(0, 100, "NaN"),
        lambda: Rate(0, 100, -1),
        lambda: Rate(0, 100, True),
        lambda: Rate(0, 100, 1, reference_ms=0),
        lambda: _run(_obs(0, 2), _obs(1, 3)),
        lambda: _run(_obs(0, 2, _candidate("x")), _obs(2, 3, _candidate("x"))),
        lambda: _run(rates=[Rate(0, 2, 1), Rate(1, 3, 1)]),
        lambda: _run(reviews=[Review("x", 0, 1, "A", "R", "reason")]),
        lambda: _run(_obs(0, 1, _candidate("x")), reviews=[Review("x", 0, 2, "A", "R", "reason")]),
        lambda: _run(
            _obs(0, 2, _candidate("x")), reviews=[Review("x", 0, 2, "A", "R", "reason")] * 2
        ),
        lambda: Review("x", 0, 1, "A", "R", " "),
    ],
)
def test_invalid_inputs_fail_closed(bad):
    with pytest.raises(ConfigError):
        bad()

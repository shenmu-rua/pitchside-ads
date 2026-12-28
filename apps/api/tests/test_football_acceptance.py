"""Isolated SQLite tests driven by synthetic football exposure evidence."""

import hashlib
import json
import secrets
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
from threading import Barrier

import pytest

from pitchside_ads.football.exposure import Candidate, Observation, Rules, compute
from pitchside_api import football_acceptance as acceptance
from pitchside_api.football_acceptance import AcceptanceDenied, AcceptanceService, verify_export
from pitchside_api.football_store import FootballStore, StoreConflict, StoreError, StoreNotFound

NAMES = {"ISSUER": "reviewer", "A": "buyer", "B": "seller"}
KEYS = {r: secrets.token_urlsafe(32) for r in NAMES}
SUMMARY = {
    "calibrated": True,
    "coverage_complete": True,
    "gaps": 0,
    "gap_ms": 0,
    "limitations": [],
    "media": {"duration_ms": 1500},
    "stages": {"model": "model-v1"},
    "source_sha256": "a" * 64,
    "frames_sha256": "b" * 64,
}
TERMS = {
    "contract_id": "contract-1",
    "video_id": "v",
    "brand_id": "brand",
    "party_a": {"id": "buyer", "name": "广告主"},
    "party_b": {"id": "seller", "name": "播出单位"},
    "metric": "effective_seconds",
    "minimum_seconds": "1.5",
    "condition": "gte",
}


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _canonical(value):
    return _digest(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )


def _seal(bundle):
    bundle.pop("bundle_sha256", None)
    bundle["bundle_sha256"] = _canonical(bundle)
    return bundle


@pytest.fixture(autouse=True)
def accounts(monkeypatch):
    for role, actor in NAMES.items():
        prefix = f"PITCHSIDE_FOOTBALL_ACCEPTANCE_{role}_"
        monkeypatch.setenv(prefix + "ID", actor)
        monkeypatch.setenv(prefix + "TOKEN_SHA256", _digest(KEYS[role]))


def _job(tmp_path, *, config=None, summary=None, ref="frame:1", ready=True):
    db = FootballStore(tmp_path / "football.db")
    db.create(
        "j",
        match_id="m",
        match_name="测试",
        video_id="v",
        source_kind="video",
        title="播出",
        config=config
        if config is not None
        else {"brand": {"gallery_sha256": "d" * 64}, "models": ["board/best"]},
    )
    if ready:
        obs = Observation(0, 1500, "cut", True, (Candidate("c", "brand", 1, 0.01, 1, 0.8, ref),))
        report = compute("v", [obs], Rules(version="test"))
        db.start("j")
        db.finish(
            "j", report, observations=[asdict(obs)], summary=SUMMARY if summary is None else summary
        )
    return AcceptanceService(db)


@pytest.fixture
def api(tmp_path):
    return _job(tmp_path)


def _args(api, role="ISSUER", **extra):
    view = api.get("j")
    return {
        "expected_revision": view["revision"],
        "expected_seq": view["seq"],
        "actor": NAMES[role],
        "credential": KEYS[role],
        **extra,
    }


def _publish(api, **overrides):
    api.save_terms("j", terms={**TERMS, **overrides}, **_args(api))
    return api.publish("j", **_args(api))


def _decision(api, role="A", **overrides):
    current = api.get("j")["current"]
    return {
        **_args(api, role),
        "version": current["version"],
        "sha256": current["sha256"],
        "decision": "confirm",
        **overrides,
    }


def _accept(api):
    assert api.decide("j", **_decision(api, "A"))["state"] == "pending"
    return api.decide("j", **_decision(api, "B"))


def _revise(api, summary=None):
    job = api.store.get("j", detail=True)
    api.store.revise(
        "j",
        job["revision"],
        job["report"],
        operator="复核员",
        reason="核对",
        summary=summary if summary is not None else job["summary"],
    )


def test_full_roundtrip_preserves_reports_and_credentials_are_absent(api, tmp_path):
    assert api.get("j")["ready"]
    view = _publish(api)
    snap = view["current"]["snapshot"]
    assert view["state"] == "pending" and not view["current"]["decisions"]
    assert snap["summary"] == SUMMARY and snap["evidence"]["frames_sha256"] == "b" * 64
    assert snap["config"]["models"] == ["board/best"]
    assert snap["report_sha256"] == _canonical(api.store.get("j", detail=True)["report"])
    assert snap["evidence"]["observations_sha256"] == _canonical(
        api.store.get("j", detail=True)["observations"]
    )
    before = api.export("j")
    assert api.verify(before)["current"]
    result = _accept(api)
    assert result["state"] == "accepted" and result["result"]["met"] is True
    assert not api.verify(before)["current"]
    assert [d["role"] for d in result["current"]["decisions"]] == ["A", "B"]
    bundle = api.export("j")
    assert bundle["sha256"] == _canonical(snap) and bundle["status"] == "accepted"
    assert all(d["sha256"] == bundle["sha256"] for d in bundle["decisions"])
    assert verify_export(json.loads(json.dumps(bundle)))["valid"]
    assert api.verify(bundle)["current"]
    backup = api.store.backup(tmp_path / "backup")
    restored = AcceptanceService(FootballStore.restore(backup, tmp_path / "copy.db"))
    assert restored.store.version == 2 and restored.get("j") == result
    assert restored.verify(bundle)["current"]
    assert [r["action"] for r in restored.store.get("j", detail=True)["audit"]][-4:] == [
        "acceptance.terms",
        "acceptance.publish",
        "acceptance.decide",
        "acceptance.decide",
    ]
    material = (
        (backup / "football.db").read_bytes()
        + json.dumps(result).encode()
        + json.dumps(bundle).encode()
    )
    for value in KEYS.values():
        assert value.encode() not in material and _digest(value).encode() not in material


@pytest.mark.parametrize(
    "name,value",
    [
        ("B_ID", "ＢＵＹＥＲ"),
        ("A_ID", "reviewer"),
        ("B_TOKEN_SHA256", _digest(KEYS["A"])),
        ("ISSUER_TOKEN_SHA256", "bad"),
        ("A_ID", None),
    ],
)
def test_invalid_configuration_allows_anonymous_draft_only(tmp_path, monkeypatch, name, value):
    env = "PITCHSIDE_FOOTBALL_ACCEPTANCE_" + name
    if value is None:
        monkeypatch.delenv(env)
    else:
        monkeypatch.setenv(env, value)
    monkeypatch.setenv("PITCHSIDE_AUTH_DISABLED", "1")
    api = _job(tmp_path)
    assert not api.ready
    with pytest.raises(AcceptanceDenied):
        api.save_terms("j", terms=TERMS, **_args(api))
    view = api.save_terms("j", terms=TERMS, expected_seq=0, expected_revision=1)
    assert view["events"][0]["role"] == "DRAFT" and view["events"][0]["actor"] == ""
    with pytest.raises(AcceptanceDenied):
        api.publish("j", **_args(api))
    with pytest.raises(AcceptanceDenied):
        api.dispute("j", reason="核对", **_args(api, "B"))


def test_no_downgrade_after_issuer_has_written(api, monkeypatch):
    _publish(api)
    monkeypatch.delenv("PITCHSIDE_FOOTBALL_ACCEPTANCE_A_ID")
    fresh = AcceptanceService(api.store)
    with pytest.raises(AcceptanceDenied):
        fresh.save_terms(
            "j", terms={**TERMS, "minimum_seconds": "9"}, expected_seq=2, expected_revision=1
        )
    assert fresh.get("j")["terms"] == TERMS


@pytest.mark.parametrize(
    "invalid",
    [
        {"video_id": "other"},
        {"minimum_seconds": "-1"},
        {"minimum_seconds": "1e3"},
        {"minimum_seconds": True},
        {"condition": "lte"},
        {"metric": "count"},
        {"party_b": {"id": "ＢＵＹＥＲ", "name": "乙"}},
        {"party_b": {"id": "other", "name": "乙"}},
        {"extra": "unknown"},
        {"brand_id": ""},
    ],
)
def test_invalid_terms_roll_back(api, invalid):
    with pytest.raises(StoreError):
        api.save_terms("j", terms={**TERMS, **invalid}, **_args(api))
    assert api.get("j")["seq"] == 0


@pytest.mark.parametrize(
    "metric,condition,minimum,met",
    [
        ("effective_seconds", "gte", "1.5", True),
        ("effective_seconds", "gt", "1.50", False),
        ("equivalent_seconds", "gte", "1.20", True),
        ("equivalent_seconds", "gt", "1.2", False),
        ("equivalent_seconds", "gte", "1.2000000000000000001", False),
        ("equivalent_seconds", "gt", "1.1999999999999999999", True),
    ],
)
def test_exact_seconds(api, metric, condition, minimum, met):
    result = _publish(api, metric=metric, condition=condition, minimum_seconds=minimum)["result"]
    assert result["met"] is met
    assert (result["effective_seconds"], result["equivalent_seconds"]) == ("1.5", "1.2")
    assert _accept(api)["result"]["met"] is met


@pytest.mark.parametrize(
    "changes",
    [
        {"calibrated": False},
        {"evidence_complete": False},
        {"coverage_complete": False},
        {"gaps": 1},
        {"gap_ms": 200},
        {"limitations": ["局部遮挡"]},
        {"calibrated": 1},
        {"coverage_complete": "true"},
    ],
)
def test_can_accept_observations_with_limitations_without_asserting_target(tmp_path, changes):
    api = _job(tmp_path, summary={**SUMMARY, **changes})
    view = _publish(api)
    assert view["limitations"] and view["current"]["snapshot"]["limitations"] == view["limitations"]
    accepted = _accept(api)
    assert accepted["state"] == "accepted" and accepted["result"]["met"] is None


def test_missing_brand_is_unknown_even_with_zero_minimum(api):
    result = _publish(api, brand_id="missing", minimum_seconds="0")["result"]
    assert result["met"] is None and result["observed_seconds"] is None
    assert _accept(api)["result"]["met"] is None


def test_no_observations_or_source_fingerprint_are_not_invented(tmp_path):
    api = _job(tmp_path, summary={})
    assert len(_publish(api)["limitations"]) >= 2
    bundle = api.export("j")
    assert bundle["source_sha256"] is None and bundle["frames_sha256"] is None
    assert bundle["snapshot"]["result"]["met"] is None


def test_premature_or_unknown_job(tmp_path):
    api = _job(tmp_path, ready=False)
    with pytest.raises(StoreConflict):
        api.save_terms("j", terms=TERMS, **_args(api))
    with pytest.raises(StoreNotFound):
        api.get("absent")
    with pytest.raises(StoreNotFound):
        api.export("j")


def test_role_version_and_repeat_enforcement(api):
    _publish(api)
    for wrong in (
        {"actor": "seller"},
        {"actor": "reviewer"},
        {"credential": KEYS["B"]},
        {"credential": ""},
    ):
        with pytest.raises(AcceptanceDenied):
            api.decide("j", **_decision(api, **wrong))
    with pytest.raises(AcceptanceDenied):
        api.decide("j", **_decision(api, "ISSUER"))
    with pytest.raises(AcceptanceDenied):
        api.publish("j", **_args(api, "A"))
    for wrong in (
        {"version": 2},
        {"sha256": "0" * 64},
        {"expected_revision": 2},
        {"expected_seq": 1},
        {"version": True},
        {"expected_revision": True},
        {"decision": "return", "reason": " "},
        {"decision": "confirm", "reason": KEYS["A"]},
    ):
        with pytest.raises(StoreError):
            api.decide("j", **_decision(api, **wrong))
    assert api.get("j")["seq"] == 2
    api.decide("j", **_decision(api))
    with pytest.raises(StoreConflict):
        api.decide("j", **_decision(api))


def test_returned_old_vote_not_reused_after_terms_or_revision_change(api):
    _publish(api)
    api.decide("j", **_decision(api))
    old = api.decide("j", **_decision(api, "B", decision="return", reason="请更正秒数"))
    assert old["state"] == "returned" and api.export("j")["status"] == "returned"
    with pytest.raises(StoreConflict):
        api.publish("j", **_args(api))
    changed = api.save_terms("j", terms={**TERMS, "minimum_seconds": "1.2"}, **_args(api))
    assert changed["state"] == "stale"
    new = api.publish("j", **_args(api))
    assert new["current"]["version"] == 2 and not new["current"]["decisions"]
    assert api.export("j", version=1)["status"] == "stale"
    assert new["history"][0]["decisions"] == old["current"]["decisions"]
    _accept(api)
    prior = api.export("j")
    _revise(api)
    assert api.get("j")["state"] == "stale" and not api.verify(prior)["current"]
    with pytest.raises(StoreConflict):
        api.decide("j", **_decision(api))
    replacement = api.publish("j", **_args(api))
    assert replacement["current"]["revision"] == 2 and not replacement["current"]["decisions"]
    with pytest.raises(StoreConflict):
        api.decide("j", **_decision(api, version=prior["version"], sha256=prior["sha256"]))


@pytest.mark.parametrize("resolution", ["corrected", "dismissed"])
def test_disputes_block_new_publications_and_invalidate_votes(api, resolution):
    _publish(api)
    _accept(api)
    with pytest.raises(StoreNotFound):
        api.dispute("j", candidate_id="other", reason="核对", **_args(api, "A"))
    view = api.dispute("j", candidate_id="c", reason="核对画面", **_args(api, "A"))
    assert view["state"] == "disputed" and view["result"]["met"] is None and view["limitations"]
    assert api.export("j")["status"] == "disputed"
    with pytest.raises(StoreConflict):
        api.dispute("j", candidate_id="c", reason="核对画面", **_args(api, "A"))
    with pytest.raises(StoreConflict):
        api.publish("j", **_args(api))
    with pytest.raises(StoreConflict):
        api.decide("j", **_decision(api))
    handling = {
        "dispute_id": view["disputes"][0]["dispute_id"],
        "resolution": resolution,
        "reason": "已核对原始画面",
    }
    with pytest.raises(AcceptanceDenied):
        api.resolve("j", **handling, **_args(api, "A"))
    if resolution == "corrected":
        with pytest.raises(StoreConflict):
            api.resolve("j", **handling, **_args(api))
        _revise(api)
    state = api.resolve("j", **handling, **_args(api))
    assert state["state"] == "stale"
    with pytest.raises(StoreConflict):
        api.resolve("j", **handling, **_args(api))
    fresh = api.publish("j", **_args(api))
    snap = fresh["current"]["snapshot"]
    assert snap["disputes"][0]["resolution"] == resolution and not fresh["current"]["decisions"]
    assert api.verify(api.export("j"))["current"]


@pytest.mark.parametrize("roles", [("A", "B"), ("A", "A")])
def test_two_concurrent_submissions_use_same_sequence_only_once(api, roles):
    _publish(api)
    barrier = Barrier(2)
    attempts = [_decision(api, role) for role in roles]

    def submit(args):
        barrier.wait(10)
        try:
            api.decide("j", **args)
            return "ok"
        except StoreConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, attempts)) == ["conflict", "ok"]
    view = api.get("j")
    assert view["seq"] == 3 and len(view["current"]["decisions"]) == 1


@pytest.mark.parametrize("column", ["config", "summary", "report", "observations"])
def test_source_drift_without_revision_is_still_detected(api, column):
    _publish(api)
    api.decide("j", **_decision(api))
    args = _decision(api, "B")
    table = {"config": "jobs", "summary": "jobs", "report": "reports", "observations": "originals"}[
        column
    ]
    with api.store._transaction(write=True) as c:
        value = json.loads(c.execute(f"SELECT {column} FROM {table}").fetchone()[0])
        if isinstance(value, dict):
            value["drift"] = 1
        else:
            value.append({"drift": 1})
        c.execute(f"UPDATE {table} SET {column}=?", (json.dumps(value),))
    assert api.get("j")["state"] == "stale"
    with pytest.raises(StoreConflict):
        api.decide("j", **args)


@pytest.mark.parametrize(
    "ref",
    [
        r"C:\data\frame.jpg",
        "/tmp/photo.png",
        r"\\host\share\file",
        "../private.jpg",
        "%2Fhome%2Fphoto",
        "file:video",
    ],
)
def test_absolute_or_escaping_paths_are_not_published(tmp_path, ref):
    api = _job(tmp_path, ref=ref)
    with pytest.raises(StoreError):
        _publish(api)
    assert api.get("j")["current"] is None


def test_atomic_failure_does_not_leave_unlogged_publication(api, monkeypatch):
    api.save_terms("j", terms=TERMS, **_args(api))

    def fail(*args, **kwargs):
        raise StoreError("synthetic")

    monkeypatch.setattr(acceptance, "_audit", fail)
    with pytest.raises(StoreError):
        api.publish("j", **_args(api))
    assert api.get("j")["seq"] == 1 and not api.get("j")["history"]


def test_immutable_tables_and_future_schema(api):
    _publish(api)
    with closing(sqlite3.connect(api.store.path, isolation_level=None)) as c:
        for table in ("acceptance_events", "acceptance_publications"):
            for sql in (f"UPDATE {table} SET job_id='x'", f"DELETE FROM {table}"):
                with pytest.raises(sqlite3.IntegrityError):
                    c.execute(sql)
        c.execute("UPDATE acceptance_schema SET version=99")
    with pytest.raises(StoreError):
        api.get("j")
    with pytest.raises(StoreError):
        AcceptanceService(api.store)


def test_partial_extension_is_rejected(api):
    with api.store._transaction(write=True) as c:
        c.execute("DROP TRIGGER acceptance_events_no_delete")
    with pytest.raises(StoreError):
        AcceptanceService(FootballStore(api.store.path))


def test_tampering_and_forged_votes_are_rejected(api):
    _publish(api)
    _accept(api)
    good = api.export("j")

    def alter(bundle, field, value):
        if field in ("actor", "role", "sha256", "decision", "version"):
            bundle["decisions"][1][field] = value
        else:
            bundle[field] = value

    for field, value in [
        ("actor", "buyer"),
        ("role", "A"),
        ("decision", "return"),
        ("sha256", "0" * 64),
        ("version", True),
        ("report_sha256", "x"),
        ("status", "pending"),
        ("revision", True),
        ("decisions", good["decisions"][:1]),
        ("job_id", "other"),
        ("extra", "wrong"),
    ]:
        bundle = deepcopy(good)
        alter(bundle, field, value)
        with pytest.raises(StoreError):
            verify_export(_seal(bundle))
    bundle = deepcopy(good)
    bundle["snapshot"]["terms"]["brand_id"] = "new"
    with pytest.raises(StoreError):
        verify_export(_seal(bundle))
    forged = deepcopy(good)
    forged["decisions"][0]["reason"] = "虚构理由"
    assert verify_export(_seal(forged))["valid"]
    with pytest.raises(StoreError):
        api.verify(forged)


@pytest.mark.parametrize("bad", [None, [], {}, True, {"snapshot": {}}, {"snapshot": {"terms": {}}}])
def test_malformed_imports_have_domain_errors(bad):
    with pytest.raises(StoreError):
        verify_export(bad)


def test_replacement_cannot_overwrite_immutable_rows(api):
    _publish(api)
    with closing(sqlite3.connect(api.store.path, isolation_level=None)) as c:
        for table in ("acceptance_events", "acceptance_publications"):
            with pytest.raises(sqlite3.IntegrityError):
                c.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM {table}")
    assert api.get("j")["state"] == "pending"


def test_escaped_credentials_never_enter_free_text(tmp_path, monkeypatch):
    value = 'one"two\\three"four'
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_ACCEPTANCE_A_TOKEN_SHA256", _digest(value))
    api = _job(tmp_path)
    _publish(api)
    with pytest.raises(StoreError):
        api.decide("j", **_decision(api, credential=value, reason="意见" + value))
    assert api.get("j")["seq"] == 2


def test_status_change_must_match_local_events(api):
    _publish(api)
    _accept(api)
    first = api.export("j")
    api.dispute("j", reason="核对位置", **_args(api, "A"))
    challenged = api.export("j")
    assert api.verify(first)["current"] is False
    assert api.verify(challenged)["current"] is False
    assert api.get("j")["history"][0]["state"] == "accepted"
    assert api.get("j")["current"]["state"] == "disputed"
    challenged["status"] = "accepted"
    with pytest.raises(StoreError):
        api.verify(_seal(challenged))


def test_one_sequence_can_refer_to_exports_before_and_after_job_revision(api):
    _publish(api)
    _accept(api)
    accepted = api.export("j")
    _revise(api)
    stale = api.export("j")
    assert stale["seq"] == accepted["seq"] and stale["status"] == "stale"
    assert api.verify(stale)["valid"] and not api.verify(accepted)["current"]
    api.publish("j", **_args(api))
    assert api.verify(api.export("j", version=1))["current"] is False
    assert api.verify(stale)["valid"]
    assert api.verify(accepted)["valid"]


def test_recomputed_summary_cannot_mask_inconsistent_quality(api):
    report = api.store.get("j", detail=True)["report"]
    report["brands"][0]["intervals"][0]["segments"][0]["quality_fraction"] = "1/3"
    api.store.revise("j", 1, report, operator="reviewer", reason="质量核对", summary=SUMMARY)
    with pytest.raises(StoreError):
        api.save_terms("j", terms=TERMS, **_args(api))


def test_revised_stream_with_no_source_uses_actual_event_digest(tmp_path):
    api = _job(tmp_path, summary={**SUMMARY, "source_sha256": None})
    _publish(api)
    bundle = api.export("j")
    assert bundle["source_sha256"] is None and bundle["frames_sha256"] == "b" * 64
    assert api.verify(bundle)["current"]

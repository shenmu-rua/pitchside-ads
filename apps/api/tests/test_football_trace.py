"""Only synthetic SQLite stores, exposure evidence and temporary accounts."""

import base64
import hashlib
import json
import secrets
import sqlite3
from dataclasses import asdict

import pytest

from pitchside_ads.football.exposure import Candidate, Observation, Rules, compute
from pitchside_api import football_acceptance as acceptance
from pitchside_api import football_trace as trace
from pitchside_api.football_acceptance import AcceptanceService
from pitchside_api.football_store import FootballStore, StoreError, _audit, _now
from pitchside_api.football_trace import acceptance_reference, trace_acceptance

_USERS = {"ISSUER": "local-signer", "A": "local-buyer", "B": "local-seller"}
_KEYS = {role: secrets.token_hex(32) for role in _USERS}
_EMPTY = {"items": [], "truncated": False}


def _add(api, job="J1", video="V_1"):
    db = api.store
    db.create(
        job,
        match_id="match",
        match_name="测试场次",
        video_id=video,
        source_kind="video",
        title="测试播出",
        config={"gallery": "internal-folder/private-index"},
    )
    db.start(job)
    candidate = Candidate("private-candidate", "private-brand", 1, 0.01, 1, 0.8, "frames/one.jpg")
    obs = Observation(0, 1500, "cut", True, (candidate,))
    db.finish(
        job,
        compute(video, [obs], Rules(version="test")),
        observations=[asdict(obs)],
        summary={"calibrated": False, "limitations": ["内部备注"]},
    )


@pytest.fixture
def api(tmp_path, monkeypatch):
    for role, user in _USERS.items():
        key = f"PITCHSIDE_FOOTBALL_ACCEPTANCE_{role}_"
        monkeypatch.setenv(key + "ID", user)
        monkeypatch.setenv(key + "TOKEN_SHA256", hashlib.sha256(_KEYS[role].encode()).hexdigest())
    service = AcceptanceService(FootballStore(tmp_path / "验收 #1.db"))
    _add(service)
    return service


def _auth(api, role="ISSUER", job="J1"):
    view = api.get(job)
    return {
        "expected_revision": view["revision"],
        "expected_seq": view["seq"],
        "actor": _USERS[role],
        "credential": _KEYS[role],
    }


def _terms(api, contract="合同 01", job="J1"):
    api.save_terms(
        job,
        terms={
            "contract_id": contract,
            "video_id": api.store.get(job)["video_id"],
            "brand_id": "private-brand",
            "party_a": {"id": _USERS["A"], "name": "客户姓名"},
            "party_b": {"id": _USERS["B"], "name": "供应方姓名"},
            "metric": "effective_seconds",
            "minimum_seconds": "1",
            "condition": "gte",
        },
        **_auth(api, job=job),
    )


def _publish(api, contract="合同 01", job="J1"):
    _terms(api, contract, job)
    return api.publish(job, **_auth(api, job=job))["current"]["sha256"]


def _vote(api, role, decision="confirm"):
    current = api.get("J1")["current"]
    return api.decide(
        "J1",
        **_auth(api, role),
        version=current["version"],
        sha256=current["sha256"],
        decision=decision,
        reason="内部签认理由",
    )


def _revise(api):
    row = api.store.get("J1", detail=True)
    api.store.revise("J1", row["revision"], row["report"], operator="内部复核员", reason="复核")


def _register_export(api, mark="a", **overrides):
    view = api.get("J1")
    entry = {
        "directory": "internal-folder",
        "archive": "private-file.zip",
        "revision": view["revision"],
        "acceptance_version": len(view["history"]),
        "acceptance_seq": view["seq"],
        "acceptance_status": view["state"],
        "archive_sha256": mark * 64,
        "sha256": mark * 64,
        "manifest_sha256": "d" * 64,
        **overrides,
    }
    with api.store._transaction(write=True) as c:
        _audit(c, "J1", _now(), "exported", revision=view["revision"], reason=json.dumps(entry))


def _dump(store):
    with store._transaction() as c:
        return tuple(c.iterdump())


def _one(api, **query):
    result = trace_acceptance(api.store, **query)
    assert not result["truncated"] and len(result["items"]) == 1
    return result["items"][0]


def test_exact_selectors_only_return_public_identifiers_and_states(api, monkeypatch):
    digest = _publish(api)
    original = api.export("J1")
    _vote(api, "A")
    before = _dump(api.store)
    monkeypatch.setattr(acceptance, "_credentials", lambda: pytest.fail("unexpected account read"))
    ref = acceptance_reference(digest)
    expected = {
        "job_id": "J1",
        "contract_id": "合同 01",
        "video_id": "V_1",
        "revision": 1,
        "version": 1,
        "sha256": digest,
        "reference": ref,
        "status": "pending",
        "current": True,
        "current_status": "pending",
        "decision_state": "pending",
        "party_a": "confirm",
        "party_b": "pending",
        "package": None,
    }
    for query in (
        {"contract_id": "合同 01"},
        {"job_id": "J1"},
        {"video_id": "V_1"},
        {"sha256": digest.upper()},
        {"reference": ref, "revision": 1, "version": 1},
    ):
        assert _one(api, **query) == expected
    for query in (
        {"job_id": "j1"},
        {"job_id": "J"},
        {"video_id": "VX1"},
        {"contract_id": "合同"},
        {"contract_id": "合同 01", "version": 2},
        {"sha256": digest, "revision": 2},
        {"sha256": original["report_sha256"]},
        {"sha256": original["bundle_sha256"]},
    ):
        assert trace_acceptance(api.store, **query) == _EMPTY
    assert before == _dump(api.store)
    assert not api.verify(original)["current"]


def test_reference_roundtrips_full_digest_and_rejects_transcription_errors(api):
    digest = _publish(api)
    ref = acceptance_reference(digest.upper())
    assert len(ref) == 52 and ref.startswith("fba1-")
    raw = base64.urlsafe_b64decode(ref[5:] + "=")
    assert raw[:32] == bytes.fromhex(digest)
    assert raw[32:] == hashlib.sha256(b"fba1-" + raw[:32]).digest()[:3]
    assert _one(api, reference=ref)["sha256"] == digest
    # Last two bits are padding and must have the unique canonical spelling.
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    alternate = ref[:-1] + alphabet[alphabet.index(ref[-1]) ^ 1]
    assert base64.urlsafe_b64decode(alternate[5:] + "=") == raw
    for invalid in (
        alternate,
        ref[:-1],
        ref + "=",
        ref.upper(),
        "fba2-" + ref[5:],
        ref[:5] + ("Z" if ref[5] != "Z" else "A") + ref[6:],
        "https://private/" + ref,
    ):
        with pytest.raises(StoreError) as error:
            trace_acceptance(api.store, reference=invalid)
        assert invalid not in str(error.value)
    assert trace_acceptance(api.store, reference=acceptance_reference("0" * 64)) == _EMPTY


@pytest.mark.parametrize(
    "query",
    [
        {},
        {"revision": 1},
        {"version": 1},
        {"job_id": "J1", "contract_id": "合同 01"},
        {"sha256": "a" * 64, "reference": acceptance_reference("a" * 64)},
        {"job_id": 1},
        {"job_id": True},
        {"video_id": ["V_1"]},
        {"contract_id": {}},
        {"contract_id": ""},
        {"job_id": " J1"},
        {"job_id": "J1 "},
        {"job_id": " \t"},
        {"video_id": "V*"},
        {"contract_id": "合同%"},
        {"job_id": "_"},
        {"job_id": "j?"},
        {"job_id": "J1,J2"},
        {"job_id": "J1' OR 1=1 --"},
        {"contract_id": "内" * 257},
        {"contract_id": "secret=example"},
        {"job_id": "../private"},
        {"job_id": "file:///x"},
        {"video_id": "C:\\private"},
        {"contract_id": "%2Fprivate"},
        {"job_id": "X\u200b"},
        {"sha256": "a" * 63},
        {"sha256": "g" * 64},
        {"sha256": [1]},
        {"reference": 1},
        {"job_id": "J1", "revision": False},
        {"job_id": "J1", "revision": 0},
        {"job_id": "J1", "version": True},
        {"job_id": "J1", "version": 2**63},
        {"job_id": "J1", "version": "1"},
        {"job_id": "J1", "version": 1.0},
        {"job_id": "J1", "limit": False},
        {"job_id": "J1", "limit": -1},
        {"job_id": "J1", "limit": 0},
        {"job_id": "J1", "limit": 51},
    ],
)
def test_invalid_queries_are_rejected_before_opening_the_database(query):
    with pytest.raises(StoreError) as error:
        trace_acceptance(None, **query)
    assert all(x not in str(error.value) for x in ("example", "private", "J1", "V_1"))


def test_multiple_jobs_for_one_contract_and_broadcast_with_strict_limit(api):
    _publish(api)
    _add(api, "J2")
    _publish(api, job="J2")
    _add(api, "J3", "V_2")
    _publish(api, job="J3")
    _add(api, "J4", "V_2")
    _publish(api, "合同 010", "J4")
    by_contract = trace_acceptance(api.store, contract_id="合同 01", limit=2)
    assert [row["job_id"] for row in by_contract["items"]] == ["J3", "J2"]
    assert by_contract["truncated"]
    assert len(trace_acceptance(api.store, contract_id="合同 01", limit=50)["items"]) == 3
    by_video = trace_acceptance(api.store, video_id="V_1", limit=2)
    assert [row["job_id"] for row in by_video["items"]] == ["J2", "J1"]
    assert not by_video["truncated"]


def test_historical_contract_and_decisions_follow_their_own_frozen_version(api):
    first = _publish(api)
    _vote(api, "A")
    assert _vote(api, "B")["result"]["met"] is None
    _register_export(api)
    _revise(api)
    old = _one(api, sha256=first)
    assert not old["current"] and old["status"] == old["current_status"] == "stale"
    assert old["decision_state"] == "accepted" and old["party_a"] == old["party_b"] == "confirm"
    assert not old["package"]["current"]
    api.publish("J1", **_auth(api))
    _publish(api, "合同 02")
    _vote(api, "B", "return")

    both = trace_acceptance(api.store, contract_id="合同 01")
    assert [(item["revision"], item["version"]) for item in both["items"]] == [(2, 2), (1, 1)]
    current = _one(api, contract_id="合同 02")
    assert current["party_b"] == "return" and current["party_a"] == "pending"
    assert current["current"] and current["status"] == "returned"
    assert current["package"] is None
    assert _one(api, revision=2, job_id="J1", version=2)["contract_id"] == "合同 01"
    assert trace_acceptance(api.store, revision=1, job_id="J1", version=3) == _EMPTY
    all_rows = trace_acceptance(api.store, job_id="J1")["items"]
    assert [item["version"] for item in all_rows] == [3, 2, 1]
    for item in all_rows:
        verified = api.verify(api.export("J1", version=item["version"]))
        assert all(item[key] == value for key, value in verified.items() if key != "valid")
    assert "内部" not in json.dumps(all_rows, ensure_ascii=False)


def test_disputes_and_terms_invalidate_but_do_not_erase_prior_signatures(api):
    _terms(api)
    assert trace_acceptance(api.store, job_id="J1") == _EMPTY
    api.publish("J1", **_auth(api))
    _vote(api, "A")
    view = api.dispute("J1", reason="争议详情", **_auth(api, "B"))
    disputed = _one(api, job_id="J1")
    assert not disputed["current"] and disputed["status"] == "disputed"
    assert disputed["party_a"] == "confirm" and disputed["decision_state"] == "pending"
    api.resolve("J1", dispute_id=view["seq"], resolution="dismissed", reason="已核对", **_auth(api))
    assert _one(api, job_id="J1")["status"] == "stale"
    api.publish("J1", **_auth(api))
    assert _one(api, job_id="J1", version=2)["party_a"] == "pending"
    _terms(api, contract="新合同")
    assert _one(api, job_id="J1", version=2)["status"] == "stale"
    assert trace_acceptance(api.store, contract_id="新合同") == _EMPTY


def test_archive_follows_exact_version_and_vote_prefix_never_exposing_paths(api):
    digest = _publish(api)
    _register_export(api, acceptance_version=None, acceptance_status=None)
    assert _one(api, sha256=digest)["package"] is None
    _register_export(api)
    expected = {
        "revision": 1,
        "acceptance_version": 1,
        "acceptance_seq": 2,
        "acceptance_status": "pending",
        "archive_sha256": "a" * 64,
        "manifest_sha256": "d" * 64,
        "current": True,
    }
    assert _one(api, sha256=digest)["package"] == expected
    _vote(api, "A")
    newer = _one(api, sha256=digest)
    assert newer["current"] and newer["status"] == "pending"
    assert newer["package"] == {**expected, "current": False}
    _vote(api, "B")
    _register_export(api, "b")
    _register_export(api, "c")
    assert _one(api, sha256=digest)["package"] == {
        **expected,
        "acceptance_seq": 4,
        "acceptance_status": "accepted",
        "archive_sha256": "c" * 64,
    }
    assert trace_acceptance(api.store, sha256="c" * 64) == _EMPTY
    _publish(api, "新合同")
    _register_export(api, "e")
    old = _one(api, sha256=digest)["package"]
    assert not old["current"] and old["archive_sha256"] == "c" * 64
    assert _one(api, job_id="J1", version=2)["package"]["archive_sha256"] == "e" * 64


@pytest.mark.parametrize(
    "changes",
    [
        {"acceptance_version": True},
        {"revision": 2},
        {"acceptance_seq": 1},
        {"acceptance_seq": 3},
        {"acceptance_status": "accepted"},
        {"manifest_sha256": "private-file.zip"},
        {"archive_sha256": "c" * 64},
        {"sha256": "private-file.zip"},
    ],
)
def test_inconsistent_archive_metadata_fails_closed(api, changes):
    _publish(api)
    _register_export(api, **changes)
    with pytest.raises(StoreError) as error:
        trace_acceptance(api.store, job_id="J1")
    assert "private-file" not in str(error.value)


def test_single_read_snapshot_survives_a_concurrent_vote(api, monkeypatch):
    _publish(api)
    _register_export(api)
    original = trace._view

    def between_queries(c, job, ready):
        assert c.in_transaction and c.execute("PRAGMA query_only").fetchone()[0] == 1
        assert c.execute("PRAGMA trusted_schema").fetchone()[0] == 0
        with pytest.raises(sqlite3.OperationalError):
            c.execute("UPDATE jobs SET title=title WHERE 0")
        _vote(api, "B")
        return original(c, job, ready)

    with monkeypatch.context() as patch:
        patch.setattr(trace, "_view", between_queries)
        before = _one(api, job_id="J1")
    after = _one(api, job_id="J1")
    assert before["party_b"] == "pending" and before["package"]["current"]
    assert after["party_b"] == "confirm" and not after["package"]["current"]


def test_missing_store_and_extension_are_not_created_or_upgraded(tmp_path):
    db = FootballStore(tmp_path / "incomplete.db")
    before = _dump(db)
    with pytest.raises(StoreError):
        trace_acceptance(db, job_id="J1")
    assert _dump(db) == before
    db.path = tmp_path / "private-location.db"
    with pytest.raises(StoreError) as error:
        trace_acceptance(db, job_id="J1")
    assert not db.path.exists() and "private-location" not in str(error.value)


@pytest.mark.parametrize("contract", ["internal/file", "LOCAL-BUYER", "供应方姓名"])
def test_does_not_reflect_path_or_known_identity_as_a_business_id(api, contract):
    _publish(api, contract)
    with pytest.raises(StoreError) as error:
        trace_acceptance(api.store, job_id="J1")
    assert contract not in str(error.value)


@pytest.mark.parametrize(
    "damage", ["schema", "trigger", "snapshot", "report", "publish", "terms", "vote"]
)
def test_inconsistent_local_records_never_return_partial_results(api, damage):
    _publish(api)
    _vote(api, "A")
    _add(api, "J2")
    _publish(api, job="J2")
    with api.store._transaction(write=True) as c:
        if damage == "schema":
            c.execute("UPDATE acceptance_schema SET version=999")
        elif damage == "trigger":
            c.execute("DROP TRIGGER acceptance_events_no_delete")
        elif damage == "report":
            c.execute("UPDATE reports SET report='{}' WHERE job_id='J1'")
        elif damage == "snapshot":
            c.execute("DROP TRIGGER acceptance_publications_no_update")
            c.execute("UPDATE acceptance_publications SET sha256=? WHERE job_id='J1'", ("0" * 64,))
            c.execute(acceptance._DDL["acceptance_publications_no_update"])
        else:
            c.execute("DROP TRIGGER acceptance_events_no_update")
            if damage == "terms":
                c.execute("""UPDATE acceptance_events SET payload=json_set(payload,'$.contract_id','private')
                             WHERE action='terms' AND job_id='J1'""")
            elif damage == "publish":
                c.execute(
                    "UPDATE acceptance_events SET payload='{}' WHERE action='publish' AND job_id='J1'"
                )
            else:
                c.execute(
                    "UPDATE acceptance_events SET actor='private' WHERE action='decide' AND job_id='J1'"
                )
            c.execute(acceptance._DDL["acceptance_events_no_update"])
    before = _dump(api.store)
    with pytest.raises(StoreError) as error:
        trace_acceptance(api.store, contract_id="合同 01")
    assert "private" not in str(error.value)
    assert before == _dump(api.store)


def test_editing_the_export_sequence_cannot_relabel_an_old_pending_package(api):
    _publish(api)
    _register_export(api)
    _vote(api, "A")
    assert not _one(api, job_id="J1")["package"]["current"]
    # Both prefixes report "pending". Check the export's actual audit position.
    with api.store._transaction(write=True) as c:
        c.execute("""UPDATE audit SET reason=json_set(reason,'$.acceptance_seq',3)
                     WHERE action='exported'""")
    with pytest.raises(StoreError):
        trace_acceptance(api.store, job_id="J1")


def test_limit_only_opens_histories_for_selected_jobs_and_reuses_a_job(api, monkeypatch):
    _publish(api)
    _add(api, "J2")
    _publish(api, job="J2")
    _publish(api, "另一个合同", job="J2")
    original = trace._view
    visited = []

    def record(c, job, ready):
        visited.append(job)
        return original(c, job, ready)

    monkeypatch.setattr(trace, "_view", record)
    result = trace_acceptance(api.store, video_id="V_1", limit=2)
    assert result["truncated"] and [item["version"] for item in result["items"]] == [2, 1]
    assert visited == ["J2"]

"""离线通知和手动日报只使用合成任务，不配置网络通道或计划。"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from pitchside_api import football_operations as ops
from pitchside_api import football_recovery as recovery
from pitchside_api.football_acceptance import AcceptanceService
from pitchside_api.football_operations import FootballOperations
from pitchside_api.football_store import (
    SCHEMA_VERSION,
    FootballStore,
    StoreError,
    StoreNotFound,
    _audit,
    _now,
)

DAY = "2024-02-29"
JID = "a" * 32


def _service(store):
    return FootballOperations(SimpleNamespace(store=store))


@pytest.fixture
def local(tmp_path):
    store = FootballStore(tmp_path / "src" / "football.sqlite3")
    return store, _service(store)


def _create(store, job=JID, *, video=None, kind="file", match="match", start=True):
    store.create(
        job,
        match_id=match,
        match_name="合成比赛",
        video_id=video or job,
        source_kind=kind,
        title="不转发的标题",
        config={"private_notes": "仅限业务库"},
    )
    if start:
        store.start(job)
        store.progress(job, processed_frames=10, processed_ms=3750)
    return job


def _finish(store, job=JID, **changes):
    row = store.get(job)
    report = {"video_id": row["video_id"], "evidence": {}, "brands": []}
    facts = {
        "observed_ms": 3500,
        "board_visible_ms": 2400,
        "unknown_ms": 0,
        "gap_ms": 0,
        "missing_evidence_frames": 0,
        "coverage_complete": True,
        "evidence_complete": True,
        "calibrated": True,
        "media": {"disconnects": 0, "stop_reason": "eof"},
    }
    return store.finish(job, report, summary={**facts, **changes})


def _event(store, job, event, revision=1):
    with store._transaction(write=True) as c:
        _audit(c, job, _now(), event, revision=revision, reason="业务内部详情")


def _query(store, sql):
    with store._transaction() as c:
        return c.execute(sql).fetchone()[0]


def test_lazy_migration_and_local_inbox_preserve_business_audit(local):
    db, svc = local
    _create(db)
    assert not _query(db, "SELECT count(*) FROM sqlite_master WHERE name GLOB 'operations_*'")
    assert svc.notices() == {"total": 0, "unread": 0, "items": []}
    assert db.version == SCHEMA_VERSION
    _finish(db)
    _event(db, JID, "export_failed")
    _event(db, JID, "exported")
    before = db.get(JID, detail=True)
    first = svc.notices(limit=1)
    assert first["total"] == first["unread"] == 2
    warning = first["items"][0]
    assert warning["kind"] == "export_failed" and warning["revision"] == 1
    assert warning["duration_ms"] is None
    done = svc.notices(offset=1)["items"][0]
    assert done["kind"] == "finished" and done["duration_ms"] >= 0
    assert done["processed_ms"] == 3750 and done["processed_frames"] == 10
    assert done["unread"] and not done["read_at"]
    read = svc.mark_read(done["id"])
    assert not read["unread"] and read["read_at"]
    assert _service(db).mark_read(done["id"]) == read
    assert svc.notices(unread_only=True) == {"total": 1, "unread": 1, "items": [warning]}
    assert db.get(JID, detail=True) == before
    with pytest.raises(StoreNotFound):
        svc.mark_read(before["audit"][0]["seq"])


def test_all_terminal_events_and_stream_interruptions_are_distinct(local):
    db, svc = local
    _create(db, kind="stream")
    _finish(db, media={"stop_reason": "operator_stop", "disconnects": 2})
    _finish(db, _create(db, "stream2", kind="stream"), media={"stop_reason": "disconnected"})
    _finish(
        db,
        _create(db, "stream3", kind="stream"),
        media={"stop_reason": "operator_stop", "disconnects": 0},
    )
    db.fail(_create(db, "failed"), "故障细节 C:/confidential/local")
    db.cancel(_create(db, "cancel", start=False))
    _create(db, "recovery")
    assert db.recover() == 1
    events = svc.notices()
    assert events["total"] == 6
    assert [e["kind"] for e in events["items"]] == [
        "recovered",
        "cancelled",
        "failed",
        "finished",
        "disconnected",
        "disconnected",
    ]
    assert events["items"][-1]["action"] == "finished"
    assert events["items"][-1]["disconnects"] == 2
    assert events["items"][-2]["disconnects"] == 1
    assert events["items"][1]["duration_ms"] is None
    raw = json.dumps(events, ensure_ascii=False)
    assert all(value not in raw for value in ("confidential", "不转发", "业务库", "故障细节"))


def test_explicit_adapter_only_retries_failure_no_leak_or_task_change(local, caplog):
    db, svc = local
    db.fail(_create(db), "模型阶段失败")
    seq = svc.notices()["items"][0]["id"]
    before = db.get(JID, detail=True)
    calls = []

    def adapter(payload):
        calls.append(payload)
        if len(calls) == 1:
            raise RuntimeError("https://private.invalid/?token=redacted-123")
        return True

    one = svc.deliver(seq, channel="stub", send=adapter)
    assert one["state"] == "retry" and one["attempts"] == 1
    assert "redacted-123" not in caplog.text + str(one) + str(svc.notices())
    assert b"redacted-123" not in db.path.read_bytes()
    svc.mark_read(seq)
    two = _service(db).deliver(seq, channel="stub", send=adapter)
    assert two["state"] == "sent" and two["attempts"] == 2
    assert svc.deliver(seq, channel="stub", send=adapter) == two
    assert len(calls) == 2 and calls[0] == calls[1] and len(calls[0]["delivery_id"]) == 64
    assert "模型阶段失败" not in str(calls)
    assert db.get(JID, detail=True) == before
    with pytest.raises(StoreError):
        svc.deliver(seq, channel="https://example.invalid", send=adapter)
    assert len(calls) == 2


def test_adapter_does_not_keep_db_write_lock_or_duplicate_concurrent_calls(local):
    db, svc = local
    db.cancel(_create(db))
    seq = svc.notices()["items"][0]["id"]
    entered, release = Event(), Event()

    def adapter(event):
        entered.set()
        return release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(svc.deliver, seq, channel="stub", send=adapter)
        try:
            assert entered.wait(5)
            assert (
                _service(db).deliver(seq, channel="stub", send=lambda _: pytest.fail())["state"]
                == "sending"
            )
            assert not svc.mark_read(seq)["unread"]
        finally:
            release.set()
        assert running.result()["state"] == "sent"


@pytest.mark.parametrize(
    "params", [{"limit": 0}, {"limit": 101}, {"offset": True}, {"offset": -1}, {"unread_only": 1}]
)
def test_invalid_page(local, params):
    _, svc = local
    with pytest.raises(StoreError):
        svc.notices(**params)


@pytest.mark.parametrize(
    "day", ["20240229", "2024-W09-4", "2026-02-29", "2024-02-29T00:00", "", None, True]
)
def test_strict_dates(local, day):
    _, svc = local
    with pytest.raises(StoreError):
        svc.daily(day, operator="质检员")


@pytest.mark.parametrize(
    "operator", ["", " 甲", "a\nb", "C:/private", "token=xyz", "rtsp://example.invalid", "a" * 65]
)
def test_no_credentials_paths_or_control_characters(local, operator):
    _, svc = local
    with pytest.raises(StoreError):
        svc.daily(DAY, operator=operator)


def test_date_is_explicit_and_shared_by_broadcast_and_correctable(local):
    db, svc = local
    _finish(db, _create(db, video="a1"))
    db.cancel(_create(db, "j2", video="a1"))
    db.cancel(_create(db, "j3", video="a2"))
    assert svc.broadcast_date(JID)["day"] is None
    first = svc.daily(DAY, operator="甲")
    assert first["created"] and first["summary"]["jobs"] == 0
    assigned = svc.set_broadcast_date(JID, DAY, operator="乙")
    assert assigned == svc.set_broadcast_date(JID, DAY, operator="甲")
    assert svc.broadcast_date("j2")["day"] == DAY
    assert svc.broadcast_date("j3")["day"] is None
    second = svc.daily(DAY, operator="丙")
    assert second["version"] == 2 and second["summary"]["jobs"] == 2
    assert second["summary"]["matches"] == second["summary"]["broadcasts"] == 1
    assert second["summary"]["finished"] == second["summary"]["cancelled"] == 1
    assert svc.daily(DAY, operator="新操作人") == {**second, "created": False}
    assert svc.daily_version(DAY, 1) == {**first, "created": False}
    svc.set_broadcast_date("j2", "2024-03-01", operator="乙")
    assert svc.daily(DAY, operator="甲") == {**first, "created": False}
    history = svc.daily_history(DAY)
    assert history["total"] == 2
    assert [r["current"] for r in history["items"]] == [False, True]
    assert svc.daily("2024-03-01", operator="甲")["summary"]["jobs"] == 2
    assert _query(db, "SELECT count(*) FROM operations_dates") == 2
    with pytest.raises(StoreNotFound):
        svc.daily_version(DAY, 3)


def test_quality_flags_and_new_version_for_revision_or_export_state(local):
    db, svc = local
    _finish(
        db,
        _create(db, kind="stream"),
        calibrated=False,
        coverage_complete=False,
        media={"stop_reason": "disconnected", "disconnects": 3},
        unknown_ms=500,
        gap_ms=430,
        evidence_complete=False,
        missing_evidence_frames=4,
    )
    _finish(db, _create(db, "image", kind="image"))
    db.fail(_create(db, "broken", match="second"), "无法分析")
    _create(db, "active")
    _create(db, "next", start=False)
    for job in (JID, "image", "broken", "active", "next"):
        svc.set_broadcast_date(job, DAY, operator="甲")
    one = svc.daily(DAY, operator="甲")
    summary = one["summary"]
    assert summary["matches"] == 2 and summary["jobs"] == 5 and summary["broadcasts"] == 5
    assert (
        summary["image_jobs"] == summary["failed"] == summary["running"] == summary["queued"] == 1
    )
    assert summary["disconnected_jobs"] == summary["missing_evidence_jobs"] == 1
    assert summary["incomplete_coverage_jobs"] == summary["uncalibrated_jobs"] == 1
    assert summary["flagged_jobs"] == 2 and summary["incomplete_metrics_jobs"] == 0
    by_job = {item["job_id"]: item for item in one["items"]}
    assert by_job[JID]["disconnects"] == 3 and by_job[JID]["revision"] == 1
    assert by_job["image"]["observed_ms"] is None and not by_job["image"]["flags"]
    assert by_job["active"]["observed_ms"] is None
    assert "board_visible_ms" not in summary and "known_ms" not in summary
    db.progress("active", processed_frames=12, processed_ms=5000)
    assert svc.daily(DAY, operator="乙")["version"] == 1
    _event(db, JID, "export_failed")
    failed = svc.daily(DAY, operator="乙")
    assert failed["version"] == 2 and failed["summary"]["export_failed_jobs"] == 1
    _event(db, JID, "exported")
    assert svc.daily(DAY, operator="乙")["version"] == 3
    old = db.get(JID, detail=True)
    db.revise(JID, 1, old["report"], summary=old["summary"], operator="丙", reason="修订复核")
    assert not any(r["current"] for r in svc.daily_history(DAY)["items"])
    four = svc.daily(DAY, operator="丁")
    assert four["created"] and four["version"] == 4
    assert next(x for x in four["items"] if x["job_id"] == JID)["revision"] == 2
    assert svc.daily_version(DAY, 1)["items"] == one["items"]
    assert svc.daily_history(DAY, limit=1, offset=1)["items"][0]["version"] == 3


def test_legacy_summary_without_metrics_is_not_silently_treated_as_clean(local):
    db, svc = local
    _create(db)
    db.finish(
        JID,
        {"video_id": JID, "evidence": {}, "brands": []},
        summary={"observed_ms": True, "calibrated": "yes"},
    )
    svc.set_broadcast_date(JID, DAY, operator="甲")
    result = svc.daily(DAY, operator="甲")
    row = result["items"][0]
    assert result["summary"]["incomplete_metrics_jobs"] == 1
    assert row["observed_ms"] is None and row["calibrated"] is None
    assert row["flags"] == ["incomplete_metrics"]


def test_backfill_leap_month_empty_day_and_transaction_rollback(local, monkeypatch):
    db, svc = local
    svc.daily(DAY, operator="甲")
    real = ops._daily

    def broken(c, day, operator):
        if day == "2024-03-01":
            raise StoreError("合成中断")
        return real(c, day, operator)

    with monkeypatch.context() as patch:
        patch.setattr(ops, "_daily", broken)
        with pytest.raises(StoreError, match="合成中断"):
            svc.backfill("2024-02-28", "2024-03-01", operator="甲")
    assert _query(db, "SELECT count(*) FROM operations_daily") == 1
    data = svc.backfill("2024-02-28", "2024-03-01", operator="甲")
    assert data["created"] == 2 and data["reused"] == 1
    assert [r["day"] for r in data["items"]] == ["2024-02-28", DAY, "2024-03-01"]
    assert svc.backfill("2024-02-28", "2024-03-01", operator="乙")["reused"] == 3
    assert svc.backfill(DAY, DAY, operator="乙")["created"] == 0
    with pytest.raises(StoreError):
        svc.backfill("2024-03-01", DAY, operator="乙")
    with pytest.raises(StoreError):
        svc.backfill("2024-01-01", "2024-02-01", operator="乙")


def test_concurrent_migration_daily_generation_and_read_receipt_are_unique(local):
    db, svc = local
    db.cancel(_create(db))

    def action(i):
        other = _service(db)
        other.set_broadcast_date(JID, DAY, operator=f"操作员{i}")
        read = other.mark_read(other.notices()["items"][0]["id"])
        return other.daily(DAY, operator=f"操作员{i}"), read

    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(action, range(10)))
    assert sum(entry["created"] for entry, _ in pairs) == 1
    assert len({entry["fingerprint"] for entry, _ in pairs}) == 1
    assert len({read["read_at"] for _, read in pairs}) == 1
    assert svc.notices()["unread"] == 0
    for table in ("operations_dates", "operations_reads", "operations_daily"):
        assert _query(db, f"SELECT count(*) FROM {table}") == 1


def test_optional_tables_backup_restore_and_read_receipt_round_trip(local, tmp_path):
    db, svc = local
    AcceptanceService(db)
    _create(db, kind="stream")
    folder = db.path.parent / "jobs" / JID
    folder.mkdir(parents=True)
    frames = b'[{"frame_index":0,"mask":null,"mask_sha256":null,"original":null,"original_sha256":null,"overlay":null,"overlay_sha256":null}]'
    (folder / "frames.json").write_bytes(frames)
    _finish(
        db,
        frames_sha256=hashlib.sha256(frames).hexdigest(),
        media={"stop_reason": "disconnected"},
        coverage_complete=False,
        missing_evidence_frames=1,
        evidence_complete=False,
    )
    original = db.get(JID, detail=True)
    registered = svc.set_broadcast_date(JID, DAY, operator="试验员")
    first = svc.daily(DAY, operator="试验员")
    notice = svc.mark_read(svc.notices()["items"][0]["id"])
    assert svc.deliver(notice["id"], channel="stub", send=lambda _: False)["state"] == "retry"
    bak, dst = tmp_path / "bak", tmp_path / "dst"
    result = recovery.create_backup(db.path.parent, bak)
    digest = result["manifest_sha256"]
    assert recovery.verify_backup(bak, manifest_sha256=digest) == result
    assert recovery.restore_backup(bak, dst, manifest_sha256=digest, apply=True)["applied"]
    restored = FootballStore(dst / "football.sqlite3")
    other = _service(restored)
    assert other.broadcast_date(JID) == registered and other.notices()["items"] == [notice]
    assert other.daily(DAY, operator="乙") == {**first, "created": False}
    assert restored.get(JID, detail=True) == original
    assert other.deliver(notice["id"], channel="stub", send=lambda _: True)["attempts"] == 2
    assert _query(db, "SELECT attempts FROM operations_delivery") == 1
    assert _query(restored, "SELECT version FROM acceptance_schema") == 1


@pytest.mark.parametrize("damage", ["schema", "trigger", "digest", "invalid_reference"])
def test_recovery_rejects_corrupted_operations_records(local, tmp_path, damage):
    db, svc = local
    db.cancel(_create(db))
    svc.set_broadcast_date(JID, DAY, operator="甲")
    svc.daily(DAY, operator="甲")
    with db._transaction(write=True) as c:
        if damage == "schema":
            c.execute("UPDATE operations_schema SET version=42")
        elif damage == "invalid_reference":
            c.execute("INSERT INTO operations_reads VALUES(1,?)", (_now(),))
        else:
            c.execute("DROP TRIGGER operations_daily_guard_update")
            if damage == "digest":
                c.execute("UPDATE operations_daily SET sha256='invalid'")
                c.execute(ops._DDL["operations_daily_guard_update"])
    bak = tmp_path / "backup"
    with pytest.raises(recovery.RecoveryError):
        recovery.create_backup(db.path.parent, bak)
    assert not bak.exists()
    _create(db, "another")
    db.cancel("another")
    assert db.get("another")["status"] == "cancelled"


def test_read_date_daily_history_append_only_guards(local):
    db, svc = local
    db.cancel(_create(db))
    svc.mark_read(svc.notices()["items"][0]["id"])
    svc.set_broadcast_date(JID, DAY, operator="甲")
    svc.daily(DAY, operator="甲")
    for name in ("operations_dates", "operations_reads", "operations_daily"):
        for command in (
            f"DELETE FROM {name}",
            f"INSERT OR REPLACE INTO {name} SELECT * FROM {name}",
        ):
            with pytest.raises(StoreError), db._transaction(write=True) as c:
                c.execute(command)
    assert svc.daily_history(DAY)["total"] == 1


def test_delivery_status_never_calls_adapter_or_retries_before_claim_expires(local):
    db, svc = local
    db.cancel(_create(db))
    seq = svc.notices()["items"][0]["id"]
    assert svc.delivery_status(seq, channel="stub") is None
    with db._transaction(write=True) as c:
        c.execute(
            "INSERT INTO operations_delivery VALUES(?,'stub','sending',1,?)",
            (seq, "2000-01-01T00:00:00.000000+00:00"),
        )
    old = svc.delivery_status(seq, channel="stub")
    assert old["state"] == "sending" and old["attempts"] == 1
    assert svc.delivery_status(seq, channel="stub") == old
    retry = svc.deliver(seq, channel="stub", send=lambda _: False)
    assert retry["state"] == "retry" and retry["attempts"] == 2
    assert svc.delivery_status(seq, channel="stub") == retry


def test_reject_private_fields_even_in_rehashed_historical_snapshot(local, tmp_path):
    db, svc = local
    db.cancel(_create(db))
    svc.set_broadcast_date(JID, DAY, operator="甲")
    svc.daily(DAY, operator="甲")
    with db._transaction(write=True) as c:
        c.execute("DROP TRIGGER operations_daily_guard_update")
        row = list(c.execute("SELECT * FROM operations_daily").fetchone())
        data = json.loads(row[5])
        data["items"][0]["notes"] = "C:/private/must-not-return"
        row[2] = ops._fingerprint(DAY, data)
        row[5] = ops._json(data)
        c.execute(
            "UPDATE operations_daily SET fingerprint=?,payload=?,sha256=?",
            (row[2], row[5], ops._sha(row[:6])),
        )
        c.execute(ops._DDL["operations_daily_guard_update"])
    with pytest.raises(StoreError) as failure:
        svc.daily_version(DAY, 1)
    assert "private" not in str(failure.value)
    with pytest.raises(recovery.RecoveryError):
        recovery.create_backup(db.path.parent, tmp_path / "bad")


def test_corrupt_read_state_and_actor_cannot_leak_to_callers(local):
    db, svc = local
    db.cancel(_create(db))
    seq = svc.notices()["items"][0]["id"]
    with db._transaction(write=True) as c:
        c.execute("INSERT INTO operations_reads VALUES(?,?)", (seq, "C:/private/read"))
        c.execute(
            "INSERT INTO operations_dates(video_id,day,operator,at) VALUES(?,?,?,?)",
            (JID, DAY, "C:/private/actor", _now()),
        )
    for call in (svc.notices, lambda: svc.broadcast_date(JID)):
        with pytest.raises(StoreError) as failure:
            call()
        assert "private" not in str(failure.value)

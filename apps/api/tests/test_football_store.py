"""仅使用本地临时 SQLite 和合成曝光结果，覆盖迁移、并发及隔离恢复。"""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from pitchside_api import football_store as store
from pitchside_api.football_store import FootballStore, StoreConflict, StoreError, StoreNotFound


@pytest.fixture
def db(tmp_path):
    return FootballStore(tmp_path / "live" / "football.db")


def _create(db, job="j", **kwargs):
    metadata = dict(
        match_id="m", match_name="甲队 客场", video_id="v", title="联赛", source_kind="video"
    )
    return db.create(job, **{**metadata, **kwargs})


def _report(brand="A", cid="c"):
    original = {
        "id": cid,
        "evidence_ref": "frame:1",
        "brand_id": "A",
        "start_ms": 0,
        "end_ms": 1500,
    }
    interval = {
        "start_ms": 0,
        "end_ms": 1500,
        "cut_id": "cut",
        "equivalent_ms": 1200,
        "segments": [{"candidate_ids": [cid], "candidate_id": cid, "start_ms": 0, "end_ms": 1500}],
    }
    edits = (
        []
        if brand == "A"
        else [
            {
                "candidate_id": cid,
                "operator": "R",
                "reason": "牌面复查",
                "start_ms": 0,
                "end_ms": 1500,
                "before": {"brand_id": "A"},
                "after": {"brand_id": brand},
            }
        ]
    )
    return {
        "video_id": "v",
        "evidence": {cid: original},
        "rates": [
            {
                "start_ms": 0,
                "end_ms": 2000,
                "price": "3000.00",
                "reference_ms": 30000,
                "currency": "CNY",
                "source": "情景",
                "scenario": True,
            }
        ],
        "reviews": edits,
        "brands": [{"brand_id": brand, "intervals": [interval]}],
    }


def _finished(db):
    _create(db, config={"models": ["board/train/2020", "logo/train/2021"], "min_score": 0.8})
    db.start("j")
    return db.finish(
        "j", _report(), observations=[{"start_ms": 0, "end_ms": 1500}], summary={"品牌": "A"}
    )


def _revise(db, brand="B", revision=1):
    return db.revise(
        "j", revision, _report(brand), operator="复核员", reason="核对原图", summary={"品牌": brand}
    )


def _counts(db):
    names = (
        "matches",
        "broadcasts",
        "jobs",
        "originals",
        "evidence",
        "reports",
        "brands",
        "rates",
        "intervals",
        "interval_evidence",
        "reviews",
        "audit",
    )
    with closing(sqlite3.connect(db.path)) as c:
        assert not c.execute("PRAGMA foreign_key_check").fetchall()
        return {name: c.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in names}


def test_reports_and_originals_survive_reopen(db):
    assert db.version == 2
    job = _finished(db)
    assert job["revision"] == 1 and job["progress_ratio"] == 1
    assert "config" not in job and "report" not in job
    assert _revise(db)["revision"] == 2
    fresh = FootballStore(db.path)
    result = fresh.get("j", detail=True)
    assert result["summary"] == {"品牌": "B"}
    assert result["config"]["min_score"] == 0.8
    assert result["observations"] == [{"start_ms": 0, "end_ms": 1500}]
    assert result["report"] == _report("B") and result["original_report"] == _report()
    assert [r["action"] for r in result["audit"]] == ["queued", "running", "finished", "revised"]
    assert result["audit"][-1]["operator"] == "复核员"
    assert result["audit"][-1]["reason"] == "核对原图"
    assert _counts(db) == dict(
        matches=1,
        broadcasts=1,
        jobs=1,
        originals=1,
        evidence=1,
        reports=2,
        brands=2,
        rates=2,
        intervals=2,
        interval_evidence=2,
        reviews=1,
        audit=4,
    )


def test_history_filtering_empty_result_and_metadata_conflict(db):
    assert db.list_jobs() == (0, [])
    with pytest.raises(StoreNotFound):
        db.get("absent")
    for i, kind in enumerate(("video", "stream", "camera", "image", "file")):
        _create(db, str(i), source_kind=kind, video_id=f"v{i}")
    assert _create(db)["status"] == "queued"
    db.start("j")
    db.finish("j", {"video_id": "v", "evidence": {}, "brands": []})
    assert db.list_jobs(status="finished") == (1, [db.get("j")])
    count, page = db.list_jobs(limit=2, offset=1)
    assert count == 6 and [r["id"] for r in page] == ["4", "3"]
    assert not set(page[0]) & {"config", "report", "audit", "observations", "original_report"}
    assert db.get("1", detail=True)["observations"] == []
    with pytest.raises(StoreConflict):
        _create(db)
    with pytest.raises(StoreConflict):
        _create(db, "new", match_id="m2")
    assert _counts(db)["matches"] == 1


def test_uncertain_progress_recovery_and_terminal_states(db):
    for job in ("running", "queued", "cancelled", "failed"):
        _create(db, job)
    db.start("running")
    assert db.progress("running", processed_frames=5, processed_ms=230)["progress_ratio"] is None
    row = db.progress("running", processed_frames=5, processed_ms=230, progress_ratio=0.5)
    for frames, ms, ratio in ((4, 230, 0.6), (6, 220, 0.7), (7, 240, 0.4)):
        with pytest.raises(StoreConflict):
            db.progress("running", processed_frames=frames, processed_ms=ms, progress_ratio=ratio)
    assert db.cancel("cancelled") == db.cancel("cancelled")
    db.fail("failed", "没有视频帧")
    _finished(db)
    reopened = FootballStore(db.path)
    assert reopened.get("running") == row
    assert reopened.recover() == 2 and reopened.recover() == 0
    assert reopened.get("running")["processed_frames"] == 5
    assert reopened.get("queued", detail=True)["audit"][-1]["action"] == "recovered"
    for job, status in (
        ("running", "failed"),
        ("queued", "failed"),
        ("cancelled", "cancelled"),
        ("failed", "failed"),
        ("j", "finished"),
    ):
        assert reopened.get(job)["status"] == status
        with pytest.raises(StoreConflict):
            db.start(job)
        with pytest.raises(StoreConflict):
            db.finish(job, _report())
        with pytest.raises(StoreConflict):
            db.progress(job, processed_frames=999, processed_ms=999)


def test_running_cancel_prevents_late_finish_or_failure(db):
    _create(db)
    db.start("j")
    db.cancel("j")
    with pytest.raises(StoreConflict):
        db.fail("j", "too late")
    with pytest.raises(StoreConflict):
        db.finish("j", _report())
    assert db.get("j", detail=True)["report"] is None


def test_atomic_foreign_key_failure_and_evidence_substitution(db):
    _finished(db)
    before = db.get("j", detail=True)
    _create(db, "other")
    db.start("other")
    db.finish("other", _report(cid="other-c"))
    counts = _counts(db)
    bad = _report("B")
    bad["brands"][0]["intervals"][0]["segments"][0]["candidate_ids"] = ["other-c"]
    with pytest.raises(StoreError):
        db.revise("j", 1, bad, operator="R", reason="test")
    bad = _report("B")
    bad["evidence"]["c"]["evidence_ref"] = "replace"
    with pytest.raises(StoreConflict):
        db.revise("j", 1, bad, operator="R", reason="test")
    assert before == db.get("j", detail=True)
    assert counts == _counts(db)


@pytest.mark.parametrize("bad", ["cut", "gap", "outside", "winner"])
def test_mismatched_evidence_cannot_be_published(db, bad):
    _create(db)
    db.start("j")
    report = _report()
    segment = report["brands"][0]["intervals"][0]["segments"][0]
    if bad == "cut":
        report["evidence"]["c"]["cut_id"] = "other"
    elif bad == "gap":
        segment["start_ms"] = 5
    elif bad == "outside":
        report["evidence"]["c"]["end_ms"] = 1499
    else:
        segment["candidate_id"] = "other"
    with pytest.raises(StoreError):
        db.finish("j", report)
    assert _counts(db)["reports"] == 0
    assert db.get("j")["status"] == "running"


def test_audit_failure_rolls_back_entire_publication(db):
    _finished(db)
    before, counts = db.get("j", detail=True), _counts(db)
    with closing(sqlite3.connect(db.path)) as c:
        c.execute("""CREATE TRIGGER block_review BEFORE INSERT ON audit WHEN NEW.action='revised'
        BEGIN SELECT RAISE(ABORT,'audit rejected'); END""")
    with pytest.raises(StoreError):
        _revise(db)
    assert before == db.get("j", detail=True) and counts == _counts(db)


def test_concurrent_reviewers_have_exactly_one_winner(db):
    _finished(db)
    barrier = Barrier(2)

    def worker(brand):
        barrier.wait(timeout=10)
        try:
            return _revise(db, brand)["summary"]["品牌"]
        except StoreConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, ("B", "C")))
    assert results.count(None) == 1
    winner = next(v for v in results if v)
    latest = db.get("j", detail=True)
    assert latest["revision"] == 2 and latest["summary"] == {"品牌": winner}
    assert latest["report"] == _report(winner) and len(latest["audit"]) == 4
    with pytest.raises(StoreConflict):
        _revise(db)


def _v1(path):
    with closing(sqlite3.connect(path)) as c, c:
        for sql in store._MIGRATIONS[1]:
            c.execute(sql)
        c.execute("PRAGMA user_version=1")
        c.execute(f"PRAGMA application_id={store._APP_ID}")
        c.execute("INSERT INTO matches VALUES ('m','甲队')")
        c.execute("INSERT INTO broadcasts VALUES ('v','m','stream')")
        c.execute("""INSERT INTO jobs(id,video_id,title,config,created_at,updated_at,status)
                     VALUES ('old','v','开场','{}','t1','t1','queued')""")


def test_migration_rollback_and_indexed_history(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    _v1(path)
    with monkeypatch.context() as m:
        m.setitem(store._MIGRATIONS, 2, (*store._MIGRATIONS[2], "invalid SQL"))
        with pytest.raises(StoreError):
            FootballStore(path)
    with closing(sqlite3.connect(path)) as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 1
        assert "progress_ratio" not in [r[1] for r in c.execute("PRAGMA table_info(jobs)")]
    migrated = FootballStore(path)
    assert migrated.version == 2 and migrated.get("old")["title"] == "开场"
    with closing(sqlite3.connect(path)) as c:
        sql = "EXPLAIN QUERY PLAN SELECT id FROM jobs WHERE status=? ORDER BY created_at DESC, id DESC"
        assert "jobs_status_time" in str(c.execute(sql, ("queued",)).fetchall())


@pytest.mark.parametrize("foreign", [True, False])
def test_foreign_and_future_databases_unchanged(tmp_path, foreign):
    path = tmp_path / "other.db"
    with closing(sqlite3.connect(path)) as c:
        if foreign:
            c.execute("CREATE TABLE records (id TEXT)")
        else:
            c.execute(f"PRAGMA application_id={store._APP_ID}")
            c.execute("PRAGMA user_version=9")
    before = path.read_bytes()
    with pytest.raises(StoreError):
        FootballStore(path)
    assert path.read_bytes() == before


def test_isolated_backup_includes_uncheckpointed_wal_and_all_revisions(db, tmp_path):
    with closing(sqlite3.connect(db.path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM jobs").fetchall()
        _finished(db)
        _revise(db)
        expected = db.get("j", detail=True)
        backup = db.backup(tmp_path / "snapshot")
    with pytest.raises(StoreConflict):
        db.backup(backup)
    with pytest.raises(StoreConflict):
        FootballStore.restore(backup, db.path)
    with pytest.raises(StoreConflict):
        FootballStore.restore(backup, backup / "new.db")
    _revise(db, "C", revision=2)
    copy = FootballStore.restore(backup, tmp_path / "isolated" / "copy.db")
    assert copy.get("j", detail=True) == expected
    _revise(copy, "D", revision=2)
    assert db.get("j")["summary"] == {"品牌": "C"}
    assert copy.get("j")["summary"] == {"品牌": "D"}


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_restore_never_overwrites_existing_files(db, tmp_path, suffix):
    backup = db.backup(tmp_path / "backup")
    guard = tmp_path / ("target.db" + suffix)
    guard.write_bytes(b"existing")
    with pytest.raises(StoreConflict):
        FootballStore.restore(backup, tmp_path / "target.db")
    assert guard.read_bytes() == b"existing"


@pytest.mark.parametrize("failure", ["changed", "future", "orphan", "missing", "lost_table"])
def test_restore_rejects_damage_even_with_matching_checksum(db, tmp_path, failure):
    _finished(db)
    source = db.backup(tmp_path / "backup")
    file, manifest = source / "football.db", source / "manifest.json"
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if failure == "changed":
        file.write_bytes(file.read_bytes() + b"damage")
    elif failure == "missing":
        manifest.unlink()
    else:
        with closing(sqlite3.connect(file)) as c, c:
            if failure == "future":
                c.execute("PRAGMA user_version=100")
                info["version"] = 100
            elif failure == "lost_table":
                c.execute("DROP TABLE reviews")
            else:
                c.execute("PRAGMA foreign_keys=OFF")
                c.execute("UPDATE interval_evidence SET candidate_id='orphan'")
        info["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(info), encoding="utf-8")
    target = tmp_path / "restored.db"
    with pytest.raises(StoreError):
        FootballStore.restore(source, target)
    assert not target.exists()
    assert db.get("j")["revision"] == 1


@pytest.mark.parametrize(
    "config",
    [
        {"input": "rtsp://fixture:x@example.invalid/live"},
        {"camera": {"password": "fixture-value"}},
        {"transport": [{"accessToken": "fixture-value"}]},
        {"source": "srt%3A%2F%2Fexample.invalid%3Fpassphrase%3Dfixture-value"},
        {"headers": {"Authorization": "Bearer fixture-value"}},
        {"api_key": "fixture-value"},
        {"secret_key": "fixture-value"},
        {"payload": "嵌套说明" * 100 + " passphrase=fixture-value"},
        {"payload": "嵌套说明" * 100 + " rtsp%253A%252F%252Ffixture.invalid"},
        {"payload": '{"password":"fixture-value"}'},
        {"stream_url": "fixture-value"},
        {"value": "authorization: fixture-value"},
        {"value": float("nan")},
    ],
)
def test_sensitive_or_invalid_input_never_committed(db, config):
    with pytest.raises(StoreError) as err:
        _create(db, config=config)
    assert "fixture" not in str(err.value) and db.list_jobs() == (0, [])
    _create(db)
    db.start("j")
    with pytest.raises(StoreError):
        db.finish("j", _report(), observations=[config])
    assert db.get("j")["status"] == "running"
    db.fail("j", "decoder: rtsp://fixture.invalid/private")
    assert "fixture" not in str(db.get("j", detail=True))
    for file in db.path.parent.iterdir():
        assert b"fixture" not in file.read_bytes()


def test_bad_ingress_and_version_are_rejected(db):
    _create(db)
    with pytest.raises(StoreConflict):
        db.finish("j", _report())
    db.start("j")
    for ratio in (True, 1.1, float("nan"), -1):
        with pytest.raises(StoreError):
            db.progress("j", processed_frames=1, processed_ms=2, progress_ratio=ratio)
    for bad in (
        {},
        {"video_id": "other"},
        dict(_report(), rates=[{}, {}]),
        dict(_report(), reviews=[{}]),
    ):
        with pytest.raises(StoreError):
            db.finish("j", bad)
        assert _counts(db)["reports"] == 0
    db.finish("j", _report())
    for revision in (True, 0, -1, None):
        with pytest.raises(StoreError):
            _revise(db, revision=revision)
    assert _counts(db)["reports"] == 1

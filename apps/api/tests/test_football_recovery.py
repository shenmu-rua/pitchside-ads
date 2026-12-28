"""每个测试用全新临时目录、合成图像和合成业务库，不接触生产数据。"""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from pitchside_ads.football.exposure import Candidate, Observation, Rules, compute
from pitchside_api import football_recovery as recovery
from pitchside_api.football_acceptance import AcceptanceService
from pitchside_api.football_store import FootballStore

JID = "8abc" * 8


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(data):
    return _sha(
        json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    )


def _job(root: Path, *, stream=False, reports=False):
    root.mkdir()
    store = FootballStore(root / "football.sqlite3")
    job = root / "jobs" / JID
    job.mkdir(parents=True)
    store.create(
        JID,
        match_id="m",
        match_name="合成试验",
        video_id="broadcast",
        title="合成测试",
        source_kind="stream" if stream else "video",
    )
    store.start(JID)
    source = None
    if not stream:
        path = job / "source.mp4"
        path.write_bytes(b"fixture-only-media" * (128 * 1024))
        source = _sha(path.read_bytes())
    frame = {
        "frame_index": 4,
        "start_ms": 0,
        "end_ms": 1500,
        "cut_id": 1,
        "source_ms": 0,
        "gap_before_ms": 0,
        "end_estimated": False,
        "width": 40,
        "height": 20,
        "board_pixels": 160,
        "area_ratio": 0.2,
    }
    for key in ("original", "overlay", "mask"):
        suffix = "png" if key == "mask" else "jpg"
        name = f"frames/000000004/{key}.{suffix}"
        file = job / name
        file.parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (40, 20), "#326858").save(file)
        frame[key] = name
        frame[key + "_sha256"] = _sha(file.read_bytes())
    frames = [frame]
    (job / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
    observations = [
        Observation(0, 1500, "1", True, (Candidate("c", "brand", 1.0, 0.02, 1.0, 0.8, "frame:4"),))
    ]
    data = compute("broadcast", observations, Rules())
    summary = {
        "media": {"kind": "stream" if stream else "file", "sampled_frames": 1, "duration_ms": 1500},
        "source_sha256": source,
        "frames_sha256": _canonical(frames),
        "stages": {"board": "fixture"},
        "limitations": [],
        "calibrated": True,
        "coverage_complete": True,
        "gaps": 0,
        "gap_ms": 0,
    }
    store.finish(JID, data, observations=[asdict(o) for o in observations], summary=summary)
    if reports:
        folder = job / "reports" / "r1"
        folder.mkdir(parents=True)
        artifacts = {
            "report.md": b"# audit\n",
            "facts.json": b"{}",
            "verify.py": b"raise RuntimeError()\n",
        }
        artifacts["SHA256SUMS"] = "".join(
            f"{_sha(v)}  {k}\n" for k, v in artifacts.items()
        ).encode()
        with ZipFile(folder.with_suffix(".zip"), "x") as archive:
            for name, raw in artifacts.items():
                (folder / name).write_bytes(raw)
                archive.writestr(name, raw)
    return store


def _publish(store, monkeypatch):
    names = {"ISSUER": "operator", "A": "buyer", "B": "seller"}
    for role, actor in names.items():
        prefix = "PITCHSIDE_FOOTBALL_ACCEPTANCE_" + role + "_"
        monkeypatch.setenv(prefix + "ID", actor)
        monkeypatch.setenv(
            prefix + "TOKEN_SHA256", _sha(("synthetic-" + role + "-token-unique").encode())
        )
    service = AcceptanceService(store)

    def auth(role):
        return {
            "expected_revision": 1,
            "expected_seq": service.get(JID)["seq"],
            "actor": names[role],
            "credential": "synthetic-" + role + "-token-unique",
        }

    terms = {
        "contract_id": "test",
        "video_id": "broadcast",
        "brand_id": "brand",
        "party_a": {"id": "buyer", "name": "甲"},
        "party_b": {"id": "seller", "name": "乙"},
        "metric": "effective_seconds",
        "minimum_seconds": "0.5",
        "condition": "gte",
    }
    service.save_terms(JID, terms=terms, **auth("ISSUER"))
    service.publish(JID, **auth("ISSUER"))
    for role in ("A", "B"):
        current = service.get(JID)["current"]
        service.decide(
            JID,
            version=current["version"],
            sha256=current["sha256"],
            decision="confirm",
            **auth(role),
        )
    return service.export(JID)


def _tree(root):
    return {
        file.relative_to(root).as_posix(): (_sha(file.read_bytes()), file.stat().st_mtime_ns)
        for file in root.rglob("*")
        if file.is_file()
    }


@pytest.mark.parametrize("stream", [False, True])
def test_closed_database_full_backup_and_read_only_preview(tmp_path, stream):
    src, bak, dst = tmp_path / "source", tmp_path / "backup", tmp_path / "empty" / "restored"
    db = _job(src, stream=stream, reports=True)
    original = db.get(JID, detail=True)
    (src / ".env").write_bytes(b"private-configuration")
    initial = _tree(src)
    result = recovery.create_backup(src, bak)
    assert result["jobs"] == 1 and result["versions"] == 1 and result["publications"] == 0
    assert _tree(src) == initial and not (bak / ".env").exists()
    assert not any(
        str(tmp_path) in v
        for v in (str(result), (bak / "manifest.jsonl").read_text(encoding="utf-8"))
    )
    frozen = _tree(bak)
    assert recovery.verify_backup(bak, manifest_sha256=result["manifest_sha256"]) == result
    assert recovery.restore_backup(bak, dst)["applied"] is False
    assert recovery.restore_backup(bak, dst, apply=1)["applied"] is False
    assert not dst.parent.exists() and _tree(bak) == frozen
    assert recovery.restore_backup(bak, dst, apply=True)["applied"] is True
    assert not (dst / "manifest.jsonl").exists()
    assert _tree(bak) == frozen
    assert FootballStore(dst / "football.sqlite3").get(JID, detail=True) == original
    for name, (sha, _) in initial.items():
        if name not in (".env", "football.sqlite3"):
            assert _sha((dst / name).read_bytes()) == sha


def test_local_settings_stay_outside_recovery(tmp_path, monkeypatch):
    src, bak, dst = tmp_path / "football", tmp_path / "backup", tmp_path / "restored"
    _job(src, reports=True)
    marker = b"synthetic-local-only-settings"
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_KEY", marker.decode())
    private = tmp_path / "private" / "football-llm.dpapi"
    private.parent.mkdir()
    private.write_bytes(marker)
    # A misconfigured local copy at the source root is also outside the inventory.
    (src / private.name).write_bytes(marker)
    digest = recovery.create_backup(src, bak)["manifest_sha256"]
    recovery.restore_backup(bak, dst, apply=True, manifest_sha256=digest)
    assert private.read_bytes() == marker
    for directory in (bak, dst):
        for file in directory.rglob("*"):
            if file.is_file():
                assert file.name != private.name and marker not in file.read_bytes()
    (bak / private.name).write_bytes(marker)
    with pytest.raises(recovery.RecoveryError):
        recovery.verify_backup(bak, manifest_sha256=digest)


def test_real_acceptance_tables_roundtrip_without_environment_material(tmp_path, monkeypatch):
    src, bak, dst = tmp_path / "source", tmp_path / "backup", tmp_path / "restored"
    db = _job(src)
    old = _publish(db, monkeypatch)
    result = recovery.create_backup(src, bak)
    assert result["publications"] == 1
    assert b"synthetic-" not in (bak / "football.sqlite3").read_bytes()
    assert recovery.restore_backup(bak, dst, apply=True)["applied"]
    assert AcceptanceService(FootballStore(dst / "football.sqlite3")).export(JID) == old


@pytest.mark.parametrize("failure", ["source", "mask", "extra", "missing", "manifest", "digest"])
def test_restore_rejects_tampered_backup_without_publishing(tmp_path, failure):
    src, bak, dst = tmp_path / "src", tmp_path / "bak", tmp_path / "new" / "restored"
    _job(src)
    digest = recovery.create_backup(src, bak)["manifest_sha256"]
    job = bak / "jobs" / JID
    if failure == "source":
        (job / "source.mp4").write_bytes(b"replaced")
    elif failure == "mask":
        (job / "frames/000000004/mask.png").write_bytes(b"wrong")
    elif failure == "extra":
        (job / "notes.txt").write_bytes(b"private")
    elif failure == "missing":
        (job / "frames.json").unlink()
    elif failure == "manifest":
        with (bak / "manifest.jsonl").open("ab") as out:
            out.write(b"{}\n")
    else:
        digest = "0" * 64
    frozen = _tree(bak)
    with pytest.raises(recovery.RecoveryError):
        recovery.restore_backup(bak, dst, apply=True, manifest_sha256=digest)
    assert not dst.parent.exists() and _tree(bak) == frozen


@pytest.mark.parametrize("failure", ["truncated", "substituted", "additional", "missing"])
def test_report_zip_must_match_directory(tmp_path, failure):
    src, bak = tmp_path / "src", tmp_path / "bak"
    _job(src, reports=True)
    folder = src / "jobs" / JID / "reports" / "r1"
    path = folder.with_suffix(".zip")
    if failure == "truncated":
        path.write_bytes(b"damaged")
    else:
        with ZipFile(path, "w") as archive:
            for item in folder.iterdir():
                if failure == "missing" and item.name == "SHA256SUMS":
                    continue
                data = item.read_bytes()
                if failure == "substituted" and item.name == "facts.json":
                    data = b"[]"
                archive.writestr(item.name, data)
            if failure == "additional":
                archive.writestr("note.txt", "unexpected")
    with pytest.raises(recovery.RecoveryError):
        recovery.create_backup(src, bak)
    assert not bak.exists()


@pytest.mark.parametrize("failure", ["orphan", "archive", "manifest", "revision", "duplicate"])
def test_issued_bundle_must_match_export_audit(tmp_path, failure):
    src, bak = tmp_path / "src", tmp_path / "bak"
    _job(src, reports=True)
    reports = src / "jobs" / JID / "reports"
    folder = reports / "r1-1234567890abcdef"
    packed = folder.with_suffix(".zip")
    (reports / "r1").rename(folder)
    (reports / "r1.zip").rename(packed)
    digest = _sha(packed.read_bytes())
    record = {
        "directory": folder.name,
        "archive": packed.name,
        "revision": 2 if failure == "revision" else 1,
        "archive_sha256": digest,
        "sha256": digest,
        "manifest_sha256": _sha((folder / "SHA256SUMS").read_bytes()),
    }
    if failure == "archive":
        # 修改 ZIP 注释不会改变任何目录文件或条目摘要。
        with ZipFile(packed, "a") as archive:
            archive.comment = b"repacked"
    if failure == "manifest":
        record["manifest_sha256"] = "0" * 64
    if failure != "orphan":
        with closing(sqlite3.connect(src / "football.sqlite3")) as conn, conn:
            for _ in range(2 if failure == "duplicate" else 1):
                conn.execute(
                    "INSERT INTO audit(job_id,at,action,revision,operator,reason)"
                    " VALUES (?, 'now', 'exported', 1, 'system', ?)",
                    (JID, json.dumps(record)),
                )
    with pytest.raises(recovery.RecoveryError, match="导出审计"):
        recovery.create_backup(src, bak)
    assert not bak.exists()


@pytest.mark.parametrize("failure", ["wal", "active", "hardlink", "schema", "oversize", "unknown"])
def test_backup_refuses_unsafe_sources(tmp_path, failure):
    src, bak = tmp_path / "src", tmp_path / "bak"
    db = _job(src)
    job = src / "jobs" / JID
    if failure == "wal":
        (src / "football.sqlite3-wal").write_bytes(b"pending")
    elif failure == "active":
        db.create(
            "a" * 32,
            match_id="m",
            match_name="合成试验",
            video_id="broadcast",
            title="排队",
            source_kind="video",
        )
    elif failure == "hardlink":
        os.link(job / "source.mp4", tmp_path / "same.mp4")
    elif failure == "schema":
        with closing(sqlite3.connect(src / "football.sqlite3")) as connection:
            connection.execute("CREATE TABLE extra(name TEXT)")
    elif failure == "unknown":
        (job / "config.env").write_bytes(b"private")
    initial = _tree(src)
    with pytest.raises(recovery.RecoveryError):
        recovery.create_backup(
            src, bak, max_bytes=100 if failure == "oversize" else recovery.DEFAULT_LIMIT
        )
    assert not bak.exists() and initial == _tree(src)


def test_no_overwrite_or_nested_destinations(tmp_path):
    src, bak, occupied = tmp_path / "src", tmp_path / "bak", tmp_path / "occupied"
    _job(src)
    recovery.create_backup(src, bak)
    occupied.mkdir()
    (occupied / "keep.txt").write_bytes(b"not empty")
    initial = _tree(tmp_path)
    for operation, origin in ((recovery.create_backup, src), (recovery.restore_backup, bak)):
        for target in (occupied, origin, origin / "nested", tmp_path):
            with pytest.raises(recovery.RecoveryError):
                operation(origin, target)
    assert initial == _tree(tmp_path)

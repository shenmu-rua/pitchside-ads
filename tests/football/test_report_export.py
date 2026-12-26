"""全合成图像和时轴。仅验证报告证据及离线交付契约。"""

from __future__ import annotations

import csv
import json
import runpy
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image, ImageDraw

from odplatform.common.errors import ConfigError
from odplatform.common.fingerprint import hash_file
from odplatform.football.export_verify import IMAGES, MANIFEST, TABLES, digest, verify_bundle
from odplatform.football.exposure import Candidate, Observation, Rate, Review, Rules
from odplatform.football.registry import STAGES


def _data(root: Path, *, image=False, priced=False):
    frames, observations = [], []
    for index in [1] if image else [1, 3, 8]:
        start = len(frames) * 1000
        end = 0 if image else start + 1000
        visible = index != 8
        row = {
            "frame_index": index,
            "start_ms": start,
            "end_ms": end,
            "cut_id": 0,
            "source_ms": None if image else start,
            "gap_before_ms": 0,
            "end_estimated": index == 8,
            "width": 640,
            "height": 360,
            "board_pixels": 46080 if visible else 0,
            "area_ratio": 0.2 if visible else 0,
            "logos": [],
            "tracks": [],
        }
        for kind in IMAGES:
            if not visible:
                row[kind] = row[kind + "_sha256"] = None
                continue
            suffix = "png" if kind == "mask" else "jpg"
            name = f"frames/{index:09}/{kind}.{suffix}"
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            pic = Image.new("RGB", (640, 360), "#245E44")
            canvas = ImageDraw.Draw(pic)
            canvas.rectangle((0, 0, 639, 89), fill="#2A3C54")
            canvas.rectangle((0, 90, 639, 161), fill="#E2E7EF")
            canvas.text((74, 105), "SAMPLE   /   2026", fill="#164274", font_size=35)
            canvas.arc((218, 200, 422, 390), 0, 360, fill="#C5DAD1", width=3)
            canvas.line((320, 162, 320, 359), fill="#C5DAD1", width=3)
            if kind == "mask":
                pic = Image.new("L", (640, 360), 0)
                ImageDraw.Draw(pic).rectangle((0, 90, 639, 161), fill=255)
            elif kind == "overlay":
                canvas.rectangle((0, 90, 639, 161), outline="#F89728", width=5)
            pic.save(path)
            row[kind] = name
            row[kind + "_sha256"] = hash_file(path)
        frames.append(row)
        if not image:
            candidates = ()
            if visible:
                candidate = Candidate(
                    f"c{index}",
                    "原始" if index == 1 else None,
                    0.91,
                    0.02,
                    0.8,
                    0.9,
                    f"frame:{index}",
                )
                candidates = (candidate,)
            observations.append(Observation(start, end, "0", visible, candidates))
    rules = Rules("fixture-v1")
    edits = [] if image else [Review("c1", 0, 1000, "=A1", "复核员", "\t+SUM(12,34)")]
    rates = [Rate(0, 3000, 300, source="样本说明")] if priced else []
    report = STAGES.get("exposure")()("broadcast", observations, rules, reviews=edits, rates=rates)
    job = {
        "id": "fixture-task",
        "video_id": "broadcast",
        "status": "finished",
        "revision": 2,
        "match_id": "match",
        "match_name": "合成比赛",
        "title": "离线测试",
        "source_kind": "image" if image else "file",
        "config": {"source": "C:/private/fixture.mp4", "token": "do-not-export"},
        "summary": {
            "source_sha256": "f" * 64,
            "frames_sha256": digest(frames),
            "limitations": ["仅供测试"],
            "stages": {"board": "demo-v1", "logo": "fixture-v2"},
            "media": {
                "kind": "image" if image else "file",
                "sampled_frames": len(frames),
                "time_base": "opencv_pos_msec",
                "gaps": 0,
                "gap_ms": 0,
            },
        },
        "report": report,
        "audit": [{"operator": "  ＠SUM(B2:B3)", "reason": '=HYPERLINK("hidden")', "revision": 2}],
    }
    job["observations"] = json.loads(json.dumps([asdict(obs) for obs in observations]))
    job["original_report"] = STAGES.get("exposure")()("broadcast", observations, rules)
    return job, frames


def _signed(job: dict):
    snapshot = {
        "report": job["report"],
        "job_id": job["id"],
        "revision": job["revision"],
        "version": 1,
        "terms": {"party_a": {"id": "A1"}, "party_b": {"id": "B2"}},
        "summary": job["summary"],
    }
    snapshot["evidence"] = {
        "observations_sha256": digest(job["observations"]),
        "source_sha256": job["summary"]["source_sha256"],
        "frames_sha256": job["summary"]["frames_sha256"],
        "candidates_sha256": digest(job["report"]["evidence"]),
        "reviews_sha256": digest(job["report"]["reviews"]),
    }
    record = {
        "schema_version": 1,
        "kind": "football-acceptance",
        "job_id": job["id"],
        "revision": 2,
        "version": 1,
        "sha256": digest(snapshot),
        "report_sha256": digest(job["report"]),
        "source_sha256": job["summary"]["source_sha256"],
        "frames_sha256": job["summary"]["frames_sha256"],
        "status": "accepted",
        "snapshot": snapshot,
        "decisions": [],
    }
    for role, actor in (("A", "A1"), ("B", "B2")):
        record["decisions"].append(
            {
                "actor": actor,
                "role": role,
                "decision": "confirm",
                "at": "2026-12-25",
                "reason": "已核对明细",
                "sha256": record["sha256"],
                "revision": 2,
                "version": 1,
            }
        )
    record["bundle_sha256"] = digest(record)
    return record


def _read(folder, name):
    with (folder / "csv" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _run(root, *args, **kwargs):
    return STAGES.get("report-export")()(*args, root / "media", root / "bundle", **kwargs)


def test_staged_export_keeps_provenance_and_is_portable(tmp_path, monkeypatch):
    root = tmp_path
    job, frames = _data(root / "media")
    original = deepcopy(job)
    confirm = _signed(job)
    assist = {
        "mode": "external",
        "reason": "ok",
        "order": ["brand_count", "known_ms", "observed_ms", "unknown_ms", "board_visible_ms"],
        "lines": ["伪造金额999999"],
        "token": "do-not-export",
    }
    info = _run(root, job, frames, acceptance=confirm, assist=assist)
    assert job == original
    folder = root / info["directory"]
    archive = root / info["archive"]
    assert info["archive_sha256"] == hash_file(archive)
    assert info["image_count"] == 6
    assert info["manifest_sha256"] == hash_file(folder / MANIFEST)
    assert (
        verify_bundle(folder, manifest_sha256=info["manifest_sha256"])["file_count"]
        == info["file_count"]
    )
    with ZipFile(archive) as zipfile:
        assert len(zipfile.namelist()) == info["file_count"]
        for name in zipfile.namelist():
            assert zipfile.read(name) == (folder / name).read_bytes()
    facts = json.loads((folder / "facts.json").read_text(encoding="utf-8"))
    assert facts["report"] == job["report"] and facts["frames"] == frames
    assert facts["acceptance"] == confirm
    assert facts["assist"]["order"] == assist["order"]
    assert all((folder / "csv" / (name + ".csv")).exists() for name in TABLES)
    assert _read(folder, "brands")[0]["brand_id"] == "'=A1"
    assert _read(folder, "brands")[0]["amount"] == ""
    assert _read(folder, "reviews")[0]["reason"] == "'\t+SUM(12,34)"
    assert _read(folder, "audit")[0]["operator"] == "'  ＠SUM(B2:B3)"
    assert _read(folder, "frames")[-1]["original"] == ""
    assert _read(folder, "evidence")[0]["id"] == "c1"
    assert _read(folder, "segments")[0]["candidate_id"] == "c1"
    assert _read(folder, "intervals")[0]["equivalent_ms"] == "810.0"
    text = (folder / "report.md").read_text(encoding="utf-8")
    assert "已签认" in text and "素材使用授权" in text and "未提供有效费率" in text
    assert text.index("确认品牌数") < text.index("观察时长")
    for item in ("伪造金额", "do-not-export", "C:/private", str(root)):
        assert item not in text + str(facts)
    monkeypatch.setattr(sys, "argv", ["verify.py", "--manifest-sha256", info["manifest_sha256"]])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(folder / "verify.py"), run_name="__main__")
    assert result.value.code == 0


def test_single_image_and_independent_scenario(tmp_path):
    job, frames = _data(tmp_path / "media", image=True)
    _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    assert not _read(folder, "brands")
    assert _read(folder, "frames")[0]["start_ms"] == ""
    text = (folder / "report.md").read_text(encoding="utf-8")
    assert "不计时、不计价" in text and "0.000 秒" not in text and "20.00%" in text
    case = tmp_path / "second"
    job, frames = _data(case / "media", priced=True)
    _run(case, job, frames)
    brand = _read(case / "bundle", "brands")[0]
    assert brand["kind"] == "scenario" and brand["amount"] == "8.10"
    assert _read(case / "bundle", "charges")[0]["rate_index"] == "0"


@pytest.mark.parametrize(
    "kind", ["hidden", "bad_digest", "altered", "missing", "wrong_manifest", "link", "traversal"]
)
def test_portable_verifier_rejects_changed_package(tmp_path, kind):
    job, frames = _data(tmp_path / "media")
    _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    path = folder / frames[0]["original"]
    if kind == "wrong_manifest":
        with pytest.raises(ValueError):
            verify_bundle(folder, manifest_sha256="a" * 64)
        return
    if kind == "hidden":
        (folder / ".extra").write_text("extra", encoding="utf-8")
    elif kind == "bad_digest":
        (folder / "facts.json").write_text("{}", encoding="utf-8")
    elif kind == "altered":
        path.write_bytes(b"different")
    elif kind == "missing":
        path.unlink()
    elif kind == "link":
        (tmp_path / "link.jpg").hardlink_to(path)
    elif kind == "traversal":
        (folder / MANIFEST).write_text("a" * 64 + "  ../file\n", encoding="ascii")
    with pytest.raises(ValueError):
        verify_bundle(folder)


@pytest.mark.parametrize(
    "kind",
    [
        "stale",
        "other_task",
        "revision",
        "decisions",
        "actor",
        "digest",
        "source",
        "frames",
        "report",
        "private",
    ],
)
def test_stale_or_unbound_approval_never_exported(tmp_path, kind):
    job, frames = _data(tmp_path / "media")
    record = deepcopy(_signed(job))
    del record["bundle_sha256"]
    if kind == "stale":
        record["status"] = "stale"
    elif kind == "other_task":
        record["job_id"] = "other"
    elif kind == "revision":
        record["revision"] = 1
    elif kind == "decisions":
        record["decisions"].pop()
    elif kind == "actor":
        record["decisions"][1]["actor"] = "A1"
    elif kind == "digest":
        record["sha256"] = "a" * 64
    elif kind in ("source", "frames", "report"):
        record[kind + "_sha256"] = "b" * 64
    elif kind == "private":
        record["api_key"] = "not-for-export"
    record["bundle_sha256"] = digest(record)
    with pytest.raises(ConfigError):
        _run(tmp_path, job, frames, acceptance=record)
    assert not (tmp_path / "bundle").exists() and not (tmp_path / "bundle.zip").exists()


@pytest.mark.parametrize(
    "kind",
    [
        "wrong_hash",
        "traversal",
        "url",
        "drive",
        "mismatch",
        "hardlink",
        "orphan",
        "details",
        "counter",
        "span",
        "shape",
        "media",
        "formula",
        "secret",
        "status",
        "existing_zip",
        "existing_dir",
    ],
)
def test_bad_evidence_or_payload_never_published(tmp_path, kind):
    media = tmp_path / "media"
    job, frames = _data(media)
    frame = frames[0]
    row = job["report"]["evidence"]["c1"]
    if kind == "wrong_hash":
        frame["original_sha256"] = "a" * 64
    elif kind == "traversal":
        frame["original"] = "../original.jpg"
    elif kind == "url":
        frame["original"] = "https://fixture.invalid/test"
    elif kind == "drive":
        frame["original"] = "C:/private/original.jpg"
    elif kind == "mismatch":
        frame["original"] = frame["overlay"]
    elif kind == "hardlink":
        (tmp_path / "other.jpg").hardlink_to(media / frame["original"])
    elif kind == "orphan":
        row["evidence_ref"] = "frame:900"
    elif kind == "details":
        job["report"]["brands"][0]["intervals"][0]["segments"][0]["candidate_ids"] = ["fake"]
    elif kind == "counter":
        job["report"]["known_ms"] = 100000
    elif kind == "span":
        frames[-1]["start_ms"] = 100
    elif kind == "shape":
        frame["height"] = 361
        frame["area_ratio"] = frame["board_pixels"] / (640 * 361)
    elif kind == "media":
        (media / frame["original"]).write_bytes(b"not-a-picture")
        frame["original_sha256"] = hash_file(media / frame["original"])
    elif kind == "formula":
        job["title"] = "See C:\\private\\video.mkv"
    elif kind == "secret":
        job["summary"]["limitations"] = ["Bearer sample-hidden"]
    elif kind == "status":
        job["status"] = "running"
    elif kind == "existing_zip":
        (tmp_path / "bundle.zip").write_bytes(b"do not overwrite")
    elif kind == "existing_dir":
        (tmp_path / "bundle").mkdir()
    job["summary"]["frames_sha256"] = digest(frames)
    with pytest.raises(ConfigError) as exc:
        _run(tmp_path, job, frames)
    assert str(tmp_path) not in str(exc.value)
    if kind == "existing_zip":
        assert (tmp_path / "bundle.zip").read_bytes() == b"do not overwrite"
    else:
        assert not (tmp_path / "bundle.zip").exists()
    if kind == "existing_dir":
        assert not list((tmp_path / "bundle").iterdir())
    else:
        assert not (tmp_path / "bundle").exists()
    assert not list(tmp_path.glob(".report-*"))


def test_pdf_available_or_explicit_fallback(tmp_path, monkeypatch):
    from odplatform.football import export_pdf

    for missing in (False, True):
        base = tmp_path / str(missing)
        job, frames = _data(base / "media")
        if missing:

            def unavailable():
                raise OSError

            monkeypatch.setattr(export_pdf, "_fonts", unavailable)
        info = _run(base, job, frames)
        folder = base / "bundle"
        path = folder / "report.pdf"
        if not missing and info["pdf"]:
            assert path.read_bytes().startswith(b"%PDF-")
            assert info["pdf_reason"] is None
            assert "report.pdf" in (folder / MANIFEST).read_text(encoding="utf-8")
        else:
            assert info["pdf"] is False and not path.exists()
            assert info["pdf_reason"] in (folder / "report.md").read_text(encoding="utf-8")
        assert verify_bundle(folder)["image_count"] == 6


@pytest.mark.parametrize("where", ["observation", "original", "snapshot"])
def test_source_candidates_remain_immutable(tmp_path, where):
    job, frames = _data(tmp_path / "media")
    record = deepcopy(_signed(job))
    if where == "observation":
        job["observations"][0]["candidates"][0]["score"] = 0.01
        record = None
    elif where == "original":
        job["original_report"]["evidence"]["c1"]["id"] = "removed"
        record = None
    else:
        job["summary"]["limitations"] = ["changed"]
    with pytest.raises(ConfigError):
        _run(tmp_path, job, frames, acceptance=record)
    assert not (tmp_path / "bundle").exists()

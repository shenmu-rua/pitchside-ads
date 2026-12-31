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

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.export_verify import IMAGES, MANIFEST, TABLES, digest, verify_bundle
from pitchside_ads.football.exposure import Candidate, Observation, Rate, Review, Rules
from pitchside_ads.football.registry import STAGES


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


def test_running_exporter_uses_loaded_verifier(tmp_path, monkeypatch):
    from pitchside_ads.football import export, export_verify

    expected = Path(export_verify.__file__).read_bytes()
    replacement = tmp_path / "replacement.py"
    replacement.write_text("# another version", encoding="utf8")
    monkeypatch.setattr(export_verify, "__file__", str(replacement))
    job, frames = _data(tmp_path / "media")
    info = _run(tmp_path, job, frames)
    assert (
        (tmp_path / info["directory"] / "verify.py").read_bytes()
        == expected
        == export._VERIFIER_SOURCE
    )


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
    from pitchside_ads.football import export_pdf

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


# 标识符和权重摘要均为合成数据。只用许可页摘要测试查表，不需要实际录像。
_QATAR = "defd902ee147a3a390412b028462849c259b38b08c25d6125662d7360eaf70b8"
_GERMANY = "f19f0fc631b88e6abe04db5fa172fc313c2749f43b421d97319bcf82a89911e9"


def _detector(role):
    board = role == "board"
    stage = "mask-eval" if board else "obb-eval"
    calibration = f"fixtures/{stage}/20261225-170000-00ab"
    data = {
        "source": "validation" if board else "bundle",
        "model": "fixtures/train/20261225-160000-00ab",
        "calibration": calibration,
        "thresholds_from": calibration,
        "classes": [role],
        "task": "segment" if board else "obb",
        "predictor": "synthetic",
        "arch": "demo-mask" if board else "demo-obb",
        "imgsz": 960,
        "geometry": "visible_board_mask_union" if board else "convex_quad_crop_pixels_v1",
        "part": "val",
        "simulated": False,
        "threshold": 0.37 if board else 0.62,
        "operator": ">=",
        "weights_sha256": "7" * 64 if board else "6" * 64,
        "dataset": "fixtures@0abcde",
        "dataset_fp": "fp1:sha256:" + "1" * 64,
        "split_fp": "fp1:sha256:" + "2" * 64,
        "half": False,
        "card_sha256": "3" * 64,
        "calibration_sha256": "4" * 64,
        "params": {"device": "0", "imgsz": 960},
    }
    if board:
        data.update(run_sha256="5" * 64, train_sha256="8" * 64)
        data["params"]["hflip"] = True
    else:
        data.update(manifest_sha256="9" * 64, choice_sha256="a" * 64)
        data["params"].update(conf=0.005, iou=0.7, batch=1, rect=True, max_det=100)
    return data


def _trace_data(media, mode="no_logo_model", sha=_QATAR):
    job, frames = _data(media)
    logo = mode != "no_logo_model"
    brand = mode not in ("no_logo_model", "no_gallery", "manual")
    gallery = {"enabled": False}
    if brand:
        gallery = {
            "enabled": True,
            "model": "dinov2-small",
            "gallery_sha256": "a" * 64,
            "weights_sha256": "b" * 64,
            "revision": "2" * 40,
            "references": 7,
            "brands": 1 if mode == "single_brand" else 2,
            "threshold": None if mode == "no_thresholds" else 0.48,
            "margin": None if mode == "no_thresholds" else 0.1,
            "batch": 8,
            "calibrated": False,
            "exclusions_sha256": "c" * 64,
            "device": "0",
        }
    job["config"] = {
        "source": {"sha256": sha},
        "models": {
            "board": _detector("board"),
            "logo": _detector("logo") if logo else None,
            "brand": gallery,
            "device": "0",
        },
        "media": {"sample_fps": 1.0, "max_duration_ms": 0},
    }
    summary = job["summary"]
    summary.update(
        source_sha256=sha,
        calibrated=False,
        coverage_complete=False,
        gaps=0,
        gap_ms=0,
        evidence_complete=False,
        missing_evidence_frames=1,
        estimated_end_frames=1,
        board_visible_frames=2,
        evidence_bytes=sum(p.stat().st_size for p in media.rglob("*") if p.is_file()),
        max_evidence_bytes=1024**2,
        runtime_devices={"board": "cuda:0"},
        stages={
            "board": "segment",
            "logo": "board-logos" if logo else "no_model",
            "brand": "brand-dino" if brand else "no_gallery" if logo else "no_logo_model",
        },
    )
    summary["media"].update(
        sample_fps=1.0,
        nominal_fps=25.0,
        declared_frames=80,
        decoded_frames=75,
        declared_mismatch=True,
        stop_reason="eof",
    )
    observations = []
    for row in frames:
        visible = row["board_pixels"] > 0
        candidates = ()
        if mode in ("no_gallery", "manual") and row["frame_index"] == 1:
            candidates = (Candidate("candidate", None, 0, 0.02, 0.8, 0.9, "frame:1"),)
        observations.append(Observation(row["start_ms"], row["end_ms"], "0", visible, candidates))
    edits = [Review("candidate", 0, 1000, "A", "核对员", "人工辨认")] if mode == "manual" else []
    compute = STAGES.get("exposure")()
    job["report"] = compute("broadcast", observations, Rules("fixture-v1"), reviews=edits)
    job["original_report"] = compute("broadcast", observations, Rules("fixture-v1"))
    job["observations"] = json.loads(json.dumps([asdict(o) for o in observations]))
    return job, frames


def _facts(folder):
    return json.loads((folder / "facts.json").read_text(encoding="utf-8"))


def test_template_trial_requires_pinned_gallery_and_matching_evidence(tmp_path):
    from pitchside_ads.football.export_verify import assessment

    job, frames = _trace_data(tmp_path / "media", "no_gallery")
    job["config"]["board_logos"] = {"match_marks": True, "marks_sha256": "c" * 64}
    job["summary"]["stages"]["brand"] = "commercial-template-v1"
    job["summary"]["brand_evidence"] = {"gallery_sha256": "c" * 64}
    _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    verify_bundle(folder)
    facts = _facts(folder)
    assert facts["assessment"]["status"] == "template"
    assert facts["summary"]["template_sha256"] == "c" * 64
    record = facts["report"]["evidence"]["candidate"]
    record.update(brand_id="Example", score=0.92)
    with pytest.raises(ValueError, match="缺少本场模板证据"):
        assessment(facts)
    frames = facts["frames"]
    frames[0]["logos"] = [
        dict(
            id="candidate",
            brand_id="Example",
            template_hint="Example",
            match=dict(brand_id="Example", score=0.92, reason="matched"),
        )
    ]
    assert assessment(facts)["status"] == "template"
    frames[0]["logos"][0]["template_anchor"] = "candidate"
    with pytest.raises(ValueError, match="同屏模板参考"):
        assessment(facts)
    del frames[0]["logos"][0]["template_anchor"]
    frames[0]["logos"][0]["template_hint"] = "Other"
    with pytest.raises(ValueError, match="品牌与标志证据不符"):
        assessment(facts)


@pytest.mark.parametrize(
    "mode", ["no_logo_model", "no_gallery", "no_thresholds", "single_brand", "evaluated", "manual"]
)
def test_assessment_distinguishes_disabled_empty_and_reviewed(tmp_path, mode):
    job, frames = _trace_data(tmp_path / "media", mode)
    info = _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    facts = _facts(folder)
    report = (folder / "report.md").read_text(encoding="utf-8")
    assessment = facts["assessment"]
    rows = {(r["section"], r["field"]): r["value"] for r in _read(folder, "provenance")}
    assert assessment["status"] == rows["assessment", "status"] == mode
    assert assessment["board_visible_ms"] == 2000
    assert facts["report"] == job["report"]
    assert info["file_count"] == verify_bundle(folder)["file_count"]
    assert rows["models.board", "threshold"] == "0.37"
    assert rows["models.board.params", "hflip"] == "True"
    assert rows["summary.runtime_devices", "board"] == "cuda:0"
    assert rows["summary", "coverage_complete"] == "False"
    assert "确认品牌覆盖时长" in report and "完整覆盖 否" in report
    if mode == "evaluated":
        assert assessment["known_ms"] == assessment["unknown_ms"] == assessment["brand_count"] == 0
        assert rows["assessment", "known_ms"] == "0"
        assert "确认品牌覆盖时长 | 0.000 秒" in report
        assert "实际设备 未记录" in report and "实际设备 cuda:0" in report
        assert (
            rows["models.logo", "source"] == "bundle"
            and rows["models.logo.params", "conf"] == "0.005"
        )
    elif mode == "manual":
        assert assessment["known_ms"] == 1000 and assessment["unknown_ms"] is None
        assert "仅计入人工复核确认" in report
    else:
        assert all(assessment[k] is None for k in ("known_ms", "unknown_ms", "brand_count"))
        assert "确认品牌覆盖时长 | 未评估" in report and "确认品牌数 | 未评估" in report
        assert "确认品牌数 | 0" not in report and "空栏时长" not in report
        assert not rows["assessment", "known_ms"] and not rows["assessment", "brand_count"]


@pytest.mark.parametrize(
    "sha,title",
    [
        (_QATAR, "Enner Valencia"),
        (_GERMANY, "Japanese players"),
        ("d" * 64, None),
        (None, None),
    ],
)
def test_content_bound_media_credit_and_public_fields(tmp_path, sha, title):
    job, frames = _trace_data(tmp_path / "media", sha=sha)
    job["title"] = "Enner Valencia 与 Japanese players"
    job["config"]["models"]["board"].update(path="C:/private/weights", label="secret-model")
    job["config"]["models"]["board"]["params"]["endpoint"] = "https://internal/private"
    job["config"]["media"]["url"] = "rtsp://internal"
    job["summary"]["media"]["path"] = "C:/private/media"
    job["summary"]["license"] = {"author": "forged"}
    job["summary"]["runtime_devices"]["other"] = "http://internal"
    _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    data = _facts(folder)
    assert data["schema"] == "football-report-package-v2"
    text = (folder / "report.md").read_text(encoding="utf-8")
    csv_text = (folder / "csv/provenance.csv").read_text(encoding="utf-8")
    for token in ("private", "secret-model", "internal", "forged", "://"):
        assert token not in str(data) + text + csv_text
    if title:
        assert title in data["attribution"]["file"] and "JPEG" in data["attribution"]["changes"]
        for part in (
            "Wikimedia Commons",
            "CC BY 4.0",
            "Mehr News Agency",
            "Mehdi Mortazavian",
            "掩膜",
        ):
            assert part in text and part in csv_text
    else:
        assert data["attribution"] is None and "CC BY 4.0" not in text + csv_text


@pytest.mark.parametrize("kind", ["stream", "image", "mismatch"])
def test_no_licence_by_hash_for_non_recording(tmp_path, kind):
    job, frames = _data(tmp_path / "media", image=kind == "image")
    job["summary"]["source_sha256"] = _GERMANY
    if kind == "stream":
        job["source_kind"] = job["summary"]["media"]["kind"] = "stream"
    elif kind == "mismatch":
        job["source_kind"] = "stream"
    _run(tmp_path, job, frames)
    assert _facts(tmp_path / "bundle")["attribution"] is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("threshold", True),
        ("threshold", 1),
        ("weights_sha256", "C:/wrong"),
        ("part", "test"),
        ("arch", "https://weights"),
        ("arch", "+SUM"),
        ("model", "data/train/20261225-160000-00ab"),
        ("calibration", "fixtures/mask-eval/20261225-123456-abcd"),
        ("simulated", True),
        ("source", "remote"),
    ],
)
def test_reject_untrusted_or_contradictory_model_fields(tmp_path, key, value):
    job, frames = _trace_data(tmp_path / "media")
    job["config"]["models"]["board"][key] = value
    with pytest.raises(ConfigError):
        _run(tmp_path, job, frames)
    assert not (tmp_path / "bundle.zip").exists()


@pytest.mark.parametrize(
    "change",
    [
        "device",
        "sample_fps",
        "count",
        "decoded",
        "coverage",
        "evidence",
        "bytes",
        "source",
        "missing",
    ],
)
def test_reject_conflicting_sampling_and_evidence(tmp_path, change):
    job, frames = _trace_data(tmp_path / "media")
    summary = job["summary"]
    if change == "device":
        summary["runtime_devices"]["board"] = "cpu http://internal"
    elif change == "sample_fps":
        job["config"]["media"]["sample_fps"] = 17
    elif change == "count":
        summary["media"]["sampled_frames"] = True
    elif change == "decoded":
        summary["media"]["decoded_frames"] = 1
    elif change == "coverage":
        summary["coverage_complete"] = True
    elif change == "evidence":
        summary["evidence_complete"] = True
    elif change == "bytes":
        summary["evidence_bytes"] += 1
    elif change == "source":
        job["config"]["source"]["sha256"] = _GERMANY
    elif change == "missing":
        summary["missing_evidence_frames"] = 0
    with pytest.raises(ConfigError):
        _run(tmp_path, job, frames)
    assert not (tmp_path / "bundle.zip").exists()


def _resign(folder):
    listed = sorted(
        (path.relative_to(folder).as_posix(), path)
        for path in folder.rglob("*")
        if path.is_file() and path.name != MANIFEST
    )
    text = "".join(f"{hash_file(path)}  {name}\n" for name, path in listed)
    (folder / MANIFEST).write_bytes(text.encode("ascii"))


def _signed_models(job):
    record = _signed(job)
    snapshot = record["snapshot"]
    snapshot["config"] = job["config"]
    bound = snapshot["evidence"]
    for key, obj in (
        ("config", job["config"]),
        ("summary", job["summary"]),
        ("models", job["config"]["models"]),
        ("stages", job["summary"]["stages"]),
        ("brand", {}),
        ("rules", job["report"]["rules"]),
        ("rates", job["report"]["rates"]),
    ):
        bound[key + "_sha256"] = digest(obj)
    record["sha256"] = digest(snapshot)
    for row in record["decisions"]:
        row["sha256"] = record["sha256"]
    del record["bundle_sha256"]
    record["bundle_sha256"] = digest(record)
    return record


@pytest.mark.parametrize(
    "change",
    ["assessment", "credit", "csv", "md", "summary", "models", "schema", "extra", "metrics"],
)
def test_independent_verifier_rejects_refreshed_manifest_with_inconsistent_facts(tmp_path, change):
    job, frames = _trace_data(tmp_path / "media")
    _run(tmp_path, job, frames, acceptance=_signed_models(job))
    folder = tmp_path / "bundle"
    facts = _facts(folder)
    verify_bundle(folder)
    if change == "assessment":
        facts["assessment"]["known_ms"] = 0
    elif change == "credit":
        facts["attribution"]["author"] = "forged"
    elif change == "csv":
        path = folder / "csv/provenance.csv"
        path.write_bytes(path.read_bytes().replace(b"0.37", b"0.62"))
    elif change == "md":
        path = folder / "report.md"
        path.write_bytes(path.read_bytes().replace(b"Mehdi Mortazavian", b"forged"))
    elif change == "summary":
        facts["summary"]["runtime_devices"]["board"] = "cpu"
    elif change == "models":
        facts["models"]["board"]["weights_sha256"] = "a" * 64
    elif change == "schema":
        facts["schema"] = "football-report-package-v1"
    elif change == "extra":
        facts["models"]["board"]["path"] = "c:/private"
    elif change == "metrics":
        path = folder / "report.md"
        path.write_bytes(
            path.read_bytes().replace("确认品牌数 | 未评估".encode(), "确认品牌数 | 0".encode())
        )
    (folder / "facts.json").write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
    _resign(folder)
    with pytest.raises(ValueError):
        verify_bundle(folder)


def test_v1_bundle_still_supported(tmp_path):
    job, frames = _data(tmp_path / "media")
    _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    facts = _facts(folder)
    facts["schema"] = "football-report-package-v1"
    for key in ("assessment", "models", "attribution", "sampling"):
        del facts[key]
    del facts["summary"]["runtime_devices"]
    (folder / "csv/provenance.csv").unlink()
    (folder / "facts.json").write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
    _resign(folder)
    assert verify_bundle(folder)["image_count"] == 6


def test_reexport_of_legacy_task_never_infers_calibration_from_a_name(tmp_path):
    job, frames = _data(tmp_path / "media")
    job["config"] = {"models": ["board/best", "logo/best"]}
    job["summary"]["stages"] = {"model": "demo-v1"}
    _run(tmp_path, job, frames, acceptance=_signed_models(job))
    facts = _facts(tmp_path / "bundle")
    assert facts["models"]["board"] is None and facts["models"]["device"] is None
    assert facts["assessment"]["status"] == "recorded"
    assert facts["summary"]["stages"] == {"model": "demo-v1"}


@pytest.mark.parametrize(
    "value", ["https://internal/weights", "file:/private", "www.example.org", "C:/private"]
)
def test_signed_config_with_embedded_address_fails_closed(tmp_path, value):
    job, frames = _trace_data(tmp_path / "media")
    job["config"]["models"]["board"]["label"] = value
    with pytest.raises(ConfigError) as failure:
        _run(tmp_path, job, frames, acceptance=_signed_models(job))
    assert value not in str(failure.value)
    assert not (tmp_path / "bundle.zip").exists()


@pytest.mark.parametrize("change", ["duplicate", "unknown_device", "duration"])
def test_reject_duplicate_private_and_invalid_time_even_if_manifest_changed(tmp_path, change):
    job, frames = _trace_data(tmp_path / "media")
    _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    facts = _facts(folder)
    if change == "unknown_device":
        facts["job"]["title"] = "file:/private"
    elif change == "duration":
        facts["frames"][-1]["end_ms"] += 2
        facts["summary"]["frames_sha256"] = digest(facts["frames"])
    payload = json.dumps(facts, ensure_ascii=False)
    if change == "duplicate":
        payload = '{"schema":"football-report-package-v1",' + payload[1:]
    (folder / "facts.json").write_text(payload, encoding="utf-8")
    _resign(folder)
    with pytest.raises(ValueError):
        verify_bundle(folder)


def test_no_brand_and_no_images_has_no_spurious_conversion_credit(tmp_path):
    job, frames = _trace_data(tmp_path / "media")
    for row in frames:
        for k in IMAGES:
            row[k] = row[k + "_sha256"] = None
    job["summary"].update(
        frames_sha256=digest(frames),
        missing_evidence_frames=3,
        evidence_bytes=0,
        max_evidence_bytes=0,
    )
    info = _run(tmp_path, job, frames)
    folder = tmp_path / "bundle"
    facts = _facts(folder)
    assert info["image_count"] == 0 and "JPEG" not in facts["attribution"]["changes"]
    assert facts["assessment"]["known_ms"] is None
    text = (folder / "report.md").read_text(encoding="utf-8")
    assert "栏面可见性核验" in text and "无法解码" not in text

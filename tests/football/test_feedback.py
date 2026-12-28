"""从真实导出插件产生合成报告，检查回流授权及证据。"""

from dataclasses import asdict

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.cli.football_feedback import main
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.export_verify import digest
from pitchside_ads.football.exposure import Candidate, Observation, Review, Rules
from pitchside_ads.football.feedback import collect_feedback, read_pool
from pitchside_ads.football.registry import STAGES


def _package(root, *, missing=False, source_kind="file", exclude=True, duplicate=False):
    root.mkdir(parents=True, exist_ok=True)
    source = root / "media"
    source.mkdir()
    target = root / "report"
    frames, observations, reviews = [], [], []
    for i in range(2):
        start = i * 1000
        row = {
            "frame_index": i,
            "width": 96,
            "height": 48,
            "board_pixels": 2304,
            "area_ratio": 0.5,
            "start_ms": start,
            "end_ms": start + 1000,
            "gap_before_ms": 0,
            "end_estimated": False,
            "cut_id": 0,
            "source_ms": start,
            "logos": [{"score": 0.84, "quad": [2, 2, 33, 2, 33, 16, 2, 16], "reasons": []}],
            "tiles": [],
            "tracks": [],
            "ignored_components": 0,
            "skipped_tiles": 0,
        }
        for key in ("original", "overlay", "mask"):
            name = f"frames/{i:09}/{key}.png"
            path = source / name
            if missing:
                row[key] = row[key + "_sha256"] = None
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (96, 48), (80 if duplicate else 80 + i * 15, 0, 64)).save(path)
                row[key] = name
                row[key + "_sha256"] = hash_file(path)
        frames.append(row)
        item = Candidate(f"id{i}", "a", 0.9, 0.25, 1, 0.9, f"frame:{i}")
        observations.append(Observation(start, start + 1000, "0", True, (item,)))
    if exclude:
        reviews = [
            Review("id0", 0, 400, None, "m", "复核", exclude=True),
            Review("id0", 600, 1000, None, "n", "复核", exclude=True),
        ]
    summary = {
        "media": {"kind": "file", "time_base": "pts", "sampled_frames": 2},
        "source_sha256": "c" * 64,
        "frames_sha256": digest(frames),
        "limitations": [],
        "stages": {"logo": "test"},
    }
    job = {
        "id": "job",
        "video_id": "feed-a",
        "match_id": "a",
        "match_name": "合成",
        "title": "试验",
        "status": "finished",
        "source_kind": source_kind,
        "revision": 2,
        "summary": summary,
        "observations": [asdict(x) for x in observations],
        "report": STAGES.get("exposure")()("feed-a", observations, Rules(), reviews=reviews),
    }
    exported = STAGES.get("report-export")()(job, frames, source, target)
    approval = {
        "schema": "football-development-v1",
        "version": "dev-a",
        "matches": {"a": "train", "b": "val", "c": "test"},
        "reserved_sha256": [],
        "recordings": [
            {
                "match_id": "a",
                "video_id": "feed-a",
                "use": "development",
                "source_sha256": "c" * 64,
                "approval": "permit-a",
                "manifest_sha256": exported["manifest_sha256"],
            }
        ],
    }
    return target, approval


@pytest.fixture(autouse=True)
def _skip_optional_pdf(monkeypatch):
    monkeypatch.setattr("pitchside_ads.football.export.write_pdf", lambda *_: "合成样例，无 PDF")


@pytest.fixture(scope="module")
def _example(tmp_path_factory):
    from pytest import MonkeyPatch

    with MonkeyPatch.context() as patch:
        patch.setattr("pitchside_ads.football.export.write_pdf", lambda *_: "单位测试")
        return _package(tmp_path_factory.mktemp("case"))


def test_exclusions_do_not_become_negatives(tmp_path, _example):
    report, grant = _example
    file = tmp_path / "permit.json"
    write_json(file, grant)
    root = tmp_path / "pool"
    result = collect_feedback([report], file, root)
    assert result["events"] == 2 and result["samples"] == 1
    pool = read_pool(root, pool_sha256=result["pool_sha256"])
    (item,) = pool["items"]
    assert item["status"] == "unlabeled" and item["split"] == "train" and "objects" not in item
    assert len(item["references"][0]["events"]) == 2 and len(item["proposals"]) == 1
    assert not list(root.rglob("*.txt"))
    with pytest.raises(ConfigError):
        collect_feedback([report], file, root)
    with pytest.raises(ConfigError):
        read_pool(root, pool_sha256="a" * 64)
    (root / "images" / item["id"]).write_bytes(b"changed")
    with pytest.raises(ConfigError):
        read_pool(root, pool_sha256=result["pool_sha256"])


def test_explicit_all_only_for_development(tmp_path, _example):
    report, grant = _example
    file = tmp_path / "permit.json"
    write_json(file, grant)
    destination = tmp_path / "all"
    run = CliRunner().invoke(
        main, ["--approval", str(file), "--target", str(destination), "--all-frames", str(report)]
    )
    assert run.exit_code == 0, run.output
    result = read_pool(destination, pool_sha256=hash_file(destination / "pool.json"))
    assert len(result["items"]) == 2


@pytest.mark.parametrize(
    "reason",
    [
        "val",
        "test",
        "sha",
        "source",
        "version",
        "missing",
        "use",
        "reserved",
        "unknown",
        "twice",
        "video",
        "replayed",
        "embedded",
        "invalid_kind",
        "blocked_image",
    ],
)
def test_authority_and_pinned_sources(tmp_path, _example, reason):
    from copy import deepcopy

    report, grant = deepcopy(_example)
    permit = grant["recordings"][0]
    reports = [report]
    if reason in ("val", "test"):
        grant["matches"]["a"] = reason
        grant["matches"]["d"] = "train"
    elif reason == "sha":
        permit["manifest_sha256"] = "d" * 64
    elif reason == "source":
        permit["source_sha256"] = "d" * 64
    elif reason == "version":
        grant["version"] = ""
    elif reason == "missing":
        permit.pop("approval")
    elif reason == "use":
        permit["use"] = "evaluation"
    elif reason == "reserved":
        grant["reserved_sha256"] = ["c" * 64]
    elif reason == "unknown":
        permit["match_id"] = "unknown"
    elif reason == "twice":
        grant["recordings"].append(permit)
    elif reason == "video":
        permit["video_id"] = "different"
    elif reason == "replayed":
        reports.append(report)
    elif reason == "invalid_kind":
        grant["matches"]["a"] = "holdout"
    elif reason == "blocked_image":
        grant["reserved_sha256"] = [hash_file(report / "frames/000000000/original.png")]
    elif reason == "embedded":
        permit["other"] = True
    file = tmp_path / "permit.json"
    write_json(file, grant)
    destination = tmp_path / "blocked"
    with pytest.raises(ConfigError):
        collect_feedback(reports, file, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "kwargs",
    [{"missing": True}, {"source_kind": "image"}, {"source_kind": "stream"}, {"exclude": False}],
)
def test_requires_replayable_excluded_frames(tmp_path, kwargs):
    report, grant = _package(tmp_path, **kwargs)
    write_json(tmp_path / "grant.json", grant)
    with pytest.raises(ConfigError):
        collect_feedback([report], tmp_path / "grant.json", tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


def test_duplicate_frames_keep_references(tmp_path):
    report, grant = _package(tmp_path, duplicate=True)
    write_json(tmp_path / "grant.json", grant)
    info = collect_feedback([report], tmp_path / "grant.json", tmp_path / "pool", all_frames=True)
    (row,) = read_pool(tmp_path / "pool", pool_sha256=info["pool_sha256"])["items"]
    assert len(row["references"]) == 2


def test_original_must_be_unchanged(tmp_path):
    report, grant = _package(tmp_path)
    write_json(tmp_path / "grant.json", grant)
    (report / "frames/000000000/original.png").write_bytes(b"changed")
    with pytest.raises(ConfigError):
        collect_feedback([report], tmp_path / "grant.json", tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()

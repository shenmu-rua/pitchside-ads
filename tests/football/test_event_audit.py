"""核验包与研究计划全部由本测试合成，既不读录像与真实任务，也不加载模型。"""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football import export
from pitchside_ads.football.event_audit import (
    _gap_context,
    _positive_coverage,
    audit_events,
    inspect_truth,
    positive_coverage,
)
from pitchside_ads.football.export_tables import write_report
from pitchside_ads.football.export_verify import IMAGES, MANIFEST, digest, verify_bundle
from pitchside_ads.football.exposure import Candidate, Observation, Rate, Review, Rules, compute


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr(export, "write_pdf", lambda *_a: "不生成合成测试 PDF")


def _detector(role):
    # 仅构造 V2 验证器所需的结构字段，所有编号和摘要都是合成占位。
    board = role == "board"
    stage = "mask-eval" if board else "obb-eval"
    calibration = f"synthetic/{stage}/20260101-010101-0a00"
    return dict(
        source="validation",
        model="synthetic/train/20260101-010101-0b00",
        calibration=calibration,
        thresholds_from=calibration,
        classes=[role],
        part="val",
        task="segment" if board else "obb",
        predictor="synthetic",
        arch="synthetic",
        imgsz=64,
        geometry="visible_board_mask_union" if board else "convex_quad_crop_pixels_v1",
        simulated=False,
        threshold=0.5,
        operator=">=",
        weights_sha256="1" * 64,
        dataset="synthetic@abcdef",
        dataset_fp="fp1:sha256:" + "3" * 64,
        split_fp="fp1:sha256:" + "4" * 64,
        half=False,
        card_sha256="5" * 64,
        calibration_sha256="6" * 64,
        run_sha256="7" * 64,
        train_sha256="8" * 64,
        params={"device": "cpu", "imgsz": 64},
    )


def _gallery():
    return dict(
        enabled=True,
        model="dinov2-small",
        gallery_sha256="a" * 64,
        weights_sha256="b" * 64,
        revision="e" * 40,
        references=4,
        brands=2,
        threshold=0.7,
        margin=0.1,
        batch=8,
        calibrated=False,
        exclusions_sha256="c" * 64,
        device="cpu",
    )


def _time_row(i, start, end, label, previous):
    visible = label is not None
    row = dict(
        frame_index=i,
        start_ms=start,
        end_ms=end,
        cut_id=0,
        source_ms=start,
        gap_before_ms=start - previous if previous is not None else 0,
        end_estimated=False,
        width=100,
        height=80,
        board_pixels=1600 if visible else 0,
        area_ratio=0.2 if visible else 0.0,
        board_visible=visible,
        logos=[],
        tracks=[],
        tiles=[],
        ignored_components=0,
        skipped_tiles=0,
        logo_status="detected" if visible else "no_board",
        brand_status="unknown" if label == "low" else "recognized" if visible else "no_board",
    )
    for kind in IMAGES:
        row[kind] = row[kind + "_sha256"] = None
    candidates = []
    if visible:
        brand = None if label == "low" else label
        name = brand or "B"
        score = 0.6 if label == "low" else 0.95
        cid = f"frame:{i}:logo:0"
        match = dict(
            reason="low_score" if not brand else "matched",
            score=score,
            margin=score - 0.2,
            best_id=name,
            second_id="B" if name == "A" else "A",
            second_score=0.2,
            reference_sha256="c" * 64,
            brand_id=brand,
        )
        quality = dict(
            area_ratio=0.01,
            position=0.0,
            clarity=0.8,
            quality=0.4,
            version="visibility-quality-v1",
            parameters={"full_edge_rms": 32.0, "min_support": 1},
        )
        row["logos"] = [
            dict(
                id=cid,
                score=0.92,
                brand_id=brand,
                reasons=[],
                quality=quality,
                match=match,
                quad=[0, 0, 10, 0, 10, 8, 0, 8],
            )
        ]
        candidates.append(Candidate(cid, brand, score, 0.01, 0.0, 0.8, f"frame:{i}"))
    return row, Observation(start, end, "0", visible, candidates)


def _bundle(root, video="v1", fps=2, schedule=None, *, edit=None):
    schedule = schedule or [(100, 600, "A"), (600, 1100, "low")]
    frames = []
    observations = []
    last = None
    for i, (a, b, label) in enumerate(schedule):
        row, obs = _time_row(i, a, b, label, last)
        frames.append(row)
        observations.append(obs)
        last = b
    rules = Rules(min_duration_ms=1)
    reviews = (
        [Review("frame:0:logo:0", schedule[0][0], schedule[0][1], "B", "user", "推翻第一条")]
        if schedule[0][2]
        else []
    )
    raw = json.loads(json.dumps([asdict(o) for o in observations]))
    prices = [Rate(0, 9999, 3000)]
    report = compute(video, observations, rules, reviews=reviews, rates=prices)
    gaps = sum(bool(row["gap_before_ms"]) for row in frames)
    gap_ms = sum(row["gap_before_ms"] for row in frames)
    source = "d" * 64
    job = {
        "id": "synthetic-" + video,
        "video_id": video,
        "match_id": "same-game",
        "match_name": "合成样例",
        "title": "受控验收",
        "source_kind": "file",
        "revision": 2,
        "status": "finished",
        "config": {
            "source": {"sha256": source},
            "media": {"sample_fps": fps, "max_duration_ms": 0},
            "models": {
                "device": "cpu",
                "board": _detector("board"),
                "logo": _detector("logo"),
                "brand": _gallery(),
            },
        },
        "summary": {
            "source_sha256": source,
            "frames_sha256": digest(frames),
            "limitations": ["仅合成验收"],
            "calibrated": False,
            "coverage_complete": not gaps,
            "evidence_complete": False,
            "gaps": gaps,
            "gap_ms": gap_ms,
            "missing_evidence_frames": len(frames),
            "estimated_end_frames": 0,
            "stages": {
                "media": "media-sampler",
                "logo": "board-logos",
                "board": "segment",
                "brand": "brand-dino",
                "quality": "visibility-quality",
                "exposure": "exposure",
            },
            "media": {
                "kind": "file",
                "time_base": "opencv_pos_msec",
                "sampled_frames": len(frames),
                "sample_fps": fps,
                "clock_estimated": False,
                "first_ms": schedule[0][0],
                "stop_reason": "eof",
                "gaps": gaps,
                "gap_ms": gap_ms,
            },
        },
        "observations": raw,
        "report": report,
        "original_report": compute(video, observations, rules),
    }
    if edit:
        edit(job, frames)
    job["summary"]["frames_sha256"] = digest(frames)
    records = root / video
    media = root / ("media-" + video)
    media.mkdir()
    exported = export.export_report(job, frames, media, records)
    return records, {
        "video_id": video,
        "sample_fps": fps,
        "manifest_sha256": exported["manifest_sha256"],
    }


def _truth():
    return dict(
        schema="football-event-truth-v1",
        source=dict(
            broadcast_id="broadcast",
            match_id="same-game",
            source_sha256="d" * 64,
            time_base="opencv_pos_msec",
            start_ms=100,
            end_ms=1100,
        ),
        protocol_ref="synthetic-manual",
        sheets=[
            dict(
                operator="viewer",
                method="independent",
                clips=[
                    dict(
                        id="play-1",
                        kind="play",
                        start_ms=100,
                        end_ms=1100,
                        review="complete",
                        cuts_ms=[],
                        events=[
                            dict(
                                id="event1",
                                placement_id="left",
                                brand_id="A",
                                occlusion="partial",
                                start_ms=100,
                                end_ms=900,
                            )
                        ],
                    )
                ],
            )
        ],
    )


def _case(root, *samples):
    bundles, specs = zip(*(samples or [_bundle(root)]), strict=True)
    truth = root / "manual.json"
    write_json(truth, _truth())
    plan = root / "plan.json"
    write_json(
        plan,
        dict(
            schema="football-event-plan-v1",
            study_id="synthetic",
            license_ref="rights-record",
            truth_sha256=hash_file(truth),
            samples=list(specs),
            min_iou=0.5,
            rules=asdict(Rules(min_duration_ms=1)),
            changes=[{"field": "position_floor", "value": 1}],
        ),
    )
    return dict(
        bundles=bundles, truth=truth, plan=plan, plan_sha256=hash_file(plan), target=root / "out"
    )


def _plan(options, doc):
    write_json(options["plan"], doc)
    options["plan_sha256"] = hash_file(options["plan"])


def _pins(root):
    return {p.relative_to(root): hash_file(p) for p in root.rglob("*") if p.is_file()}


def _results(options):
    pin = audit_events(**options)
    path = options["target"] / "events.json"
    assert path.is_file() and hash_file(path) == pin
    return read_json(path)


def _category(result, sample=0):
    return result["samples"][sample]["study"]["references"][0]["categories"][0]


def test_independent_manual_input_ignores_pricing_and_report_relabels_and_replays_exactly(tmp_path):
    options = _case(tmp_path)
    before = _pins(tmp_path)
    check = inspect_truth(options["truth"])
    assert check["mode"] == "single" and check["truth_sha256"] == hash_file(options["truth"])
    assert len(check["sheet_sha256"]) == 1
    result = _results(options)
    row = result["samples"][0]
    assert result["plan_sha256"] == options["plan_sha256"]
    assert result["truth_sha256"] == check["truth_sha256"] and result["diagnostic_only"] is True
    assert row["source"]["video_id"] == "v1" and row["source"]["source_sha256"] == "d" * 64
    assert row["source"]["ignored_reviews"] == 1 and row["source"]["time_base"] == "opencv_pos_msec"
    assert row["study"]["source_binding"] == "verified_package"
    scenario = _category(result)["scenarios"][0]
    assert [g["brand_id"] for g in scenario["metrics"]["groups"]] == ["A"]
    assert scenario["metrics"]["summary"]["unknown_ms"] == 500
    assert scenario["metrics"]["summary"]["duration_error_ms"] == -300
    assert scenario["metrics"]["summary"]["tp"] == 1
    assert scenario["metrics"]["groups"][0]["equivalent_ms"] == 200
    assert _category(result)["scenarios"][1]["vs_baseline"][0]["equivalent_ms"] == 200
    assert result["sampling_comparisons"] == []
    serialized = json.dumps(result, ensure_ascii=False)
    assert not any(
        x in serialized for x in ("推翻第一条", "amount", "valuation", "charges", str(tmp_path))
    )
    after = _pins(tmp_path)
    assert before.items() <= after.items() and len(after) == len(before) + 1
    pin = hash_file(options["target"] / "events.json")
    assert audit_events(**options, verify_sha256=pin) == pin and _pins(tmp_path) == after


def test_same_source_distinct_sample_rates_compare_raw_baselines_and_preserve_actual_timing(
    tmp_path,
):
    a = _bundle(tmp_path)
    b = _bundle(
        tmp_path,
        "v2",
        5,
        [(100, 301, "A"), (301, 489, "A"), (489, 698, "A"), (698, 900, "A"), (900, 1100, None)],
    )
    options = _case(tmp_path, a, b)
    doc = read_json(options["plan"])
    doc["samples"][1].update(elapsed_ms=921, timing_ref="lab-note")
    _plan(options, doc)
    result = _results(options)
    pair = result["sampling_comparisons"][0]
    assert (pair["baseline_video_id"], pair["video_id"]) == ("v1", "v2")
    assert pair["diagnostics"][0]["vs_baseline"][0]["duration_error_ms"] == 300
    assert pair["diagnostics"][0]["vs_baseline"][0]["abs_duration_error_ms"] == -300
    assert result["samples"][0]["source"]["elapsed_ms"] is None
    assert result["samples"][1]["source"]["elapsed_ms"] == 921
    assert _category(result, 1)["scenarios"][0]["metrics"]["summary"]["predicted_ms"] == 800


@pytest.mark.parametrize(
    "condition",
    ["same_schedule", "model_changed", "sampling_changed", "gaps", "quality_changed", "no_models"],
)
def test_no_direct_sampling_comparison_when_conditions_do_not_match(tmp_path, condition):
    def change(job, frames):
        if condition == "model_changed":
            job["config"]["models"]["board"]["weights_sha256"] = "f" * 64
        elif condition == "sampling_changed":
            job["config"]["media"]["max_gap_ms"] = 999
        elif condition == "quality_changed":
            for frame in frames:
                for item in frame["logos"]:
                    item["quality"]["parameters"]["min_support"] = 99
        elif condition == "no_models":
            del job["config"]["models"]["board"]

    schedule = (
        None
        if condition == "same_schedule"
        else [(100, 400, "A"), (500 if condition == "gaps" else 400, 1100, "A")]
    )
    options = _case(tmp_path, _bundle(tmp_path), _bundle(tmp_path, "v2", 5, schedule, edit=change))
    result = _results(options)
    diagnostic = result["sampling_comparisons"][0]["diagnostics"][0]
    assert diagnostic["vs_baseline"] is None and diagnostic["limitations"]


@pytest.mark.parametrize(
    "condition,reason",
    [
        ("end", "estimated_end"),
        ("clock", "unverified_clock"),
        ("no_clock", "unverified_clock"),
        ("timestamp", "missing_timestamp"),
        ("tiles", "incomplete_search"),
        ("unsearched", "not_searched"),
        ("no_gallery", "not_searched"),
    ],
)
def test_partial_or_unmeasured_scopes_do_not_imply_complete_coverage(tmp_path, condition, reason):
    def change(job, frames):
        if condition == "end":
            job["summary"]["estimated_end_frames"] = 1
            frames[-1]["end_estimated"] = True
        if condition == "clock":
            job["summary"]["media"]["clock_estimated"] = True
            job["summary"]["coverage_complete"] = False
        if condition == "no_clock":
            del job["summary"]["media"]["clock_estimated"]
        if condition == "timestamp":
            frames[-1]["source_ms"] = None
        if condition == "tiles":
            frames[-1]["skipped_tiles"] = 1
        if condition == "unsearched":
            job["summary"]["stages"]["brand"] = "unknown"
            job["config"]["models"]["brand"] = None
        if condition == "no_gallery":
            job["summary"]["stages"]["brand"] = "no_gallery"
            job["config"]["models"]["brand"] = {"enabled": False}

    schedule = [(100, 600, None), (600, 1100, None)] if condition == "no_gallery" else None
    result = _results(_case(tmp_path, _bundle(tmp_path, schedule=schedule, edit=change)))
    group = _category(result)
    if condition in ("clock", "no_clock", "unsearched", "no_gallery"):
        assert group["scope"] == "unavailable" and group["excluded_ms"] == {reason: 1000}
        assert group["scenarios"][0]["metrics"] is None
    else:
        assert group["scope"] == "fragments" and group["measured_ms"] == 500
        assert group["excluded_ms"] == {reason: 500}


@pytest.mark.parametrize("field", ["match_id", "source_sha256", "time_base", "time_range"])
def test_independently_rehashed_different_source_or_timebase_still_fails(tmp_path, field):
    options = _case(tmp_path)
    data = read_json(options["truth"])
    if field == "time_range":
        data["source"].update(start_ms=1200, end_ms=2200)
        clip = data["sheets"][0]["clips"][0]
        clip.update(start_ms=1200, end_ms=2200)
        clip["events"][0].update(start_ms=1200, end_ms=2000)
    else:
        data["source"][field] = {
            "match_id": "other",
            "source_sha256": "e" * 64,
            "time_base": "pts",
        }[field]
    write_json(options["truth"], data)
    doc = read_json(options["plan"])
    doc["truth_sha256"] = hash_file(options["truth"])
    _plan(options, doc)
    with pytest.raises(ConfigError):
        audit_events(**options)
    assert not options["target"].exists()


@pytest.mark.parametrize(
    "bad",
    [
        "manifest",
        "video",
        "plan-pin",
        "missing-version",
        "missing-sample",
        "fps",
        "manual-pin",
        "absolute-reference",
        "extra-field",
        "wrong-version",
        "unbounded",
        "duplicate",
        "extra-bundle",
        "wrong-license",
        "bool-time",
        "missing-timing",
        "timing-empty",
        "bad-iou",
        "malformed",
        "duplicate-json",
        "nan",
    ],
)
def test_invalid_plan_or_unbound_source_never_creates_target(tmp_path, bad):
    options = _case(tmp_path)
    doc = read_json(options["plan"])
    sample = doc["samples"][0]
    if bad == "manifest":
        sample["manifest_sha256"] = "a" * 64
    if bad == "video":
        sample["video_id"] = "not-the-same"
    if bad == "missing-version":
        del doc["rules"]["version"]
    if bad == "missing-sample":
        doc["samples"] = []
    if bad == "fps":
        sample["sample_fps"] = 99
    if bad == "manual-pin":
        doc["truth_sha256"] = "1" * 64
    if bad == "absolute-reference":
        doc["license_ref"] = r"C:\private\video"
    if bad == "extra-field":
        doc["rates"] = []
    if bad == "wrong-version":
        doc["schema"] = "future"
    if bad == "unbounded":
        doc["samples"] = [sample] * 9
    if bad == "duplicate":
        doc["samples"].append(dict(sample))
        options["bundles"] *= 2
    if bad == "extra-bundle":
        options["bundles"] *= 2
    if bad == "wrong-license":
        doc["license_ref"] = ""
    if bad == "bool-time":
        sample.update(elapsed_ms=False, timing_ref="timings")
    if bad == "missing-timing":
        sample["elapsed_ms"] = 125
    if bad == "timing-empty":
        sample.update(elapsed_ms=23, timing_ref="")
    if bad == "bad-iou":
        doc["min_iou"] = True
    _plan(options, doc)
    if bad == "plan-pin":
        options["plan_sha256"] = "1" * 64
    if bad in ("malformed", "duplicate-json", "nan"):
        raw = options["plan"].read_text(encoding="utf8")
        if bad == "malformed":
            raw = raw[:20]
        if bad == "duplicate-json":
            raw = '{"study_id":"synthetic",' + raw[1:]
        if bad == "nan":
            raw = raw.replace('"min_iou": 0.5', '"min_iou": NaN')
        options["plan"].write_text(raw, encoding="utf8")
        options["plan_sha256"] = hash_file(options["plan"])
    with pytest.raises(ConfigError) as error:
        audit_events(**options)
    assert "private" not in str(error.value) and not options["target"].exists()


def _rewrite(root, facts):
    write_json(root / "facts.json", facts)
    write_report(root, facts)
    members = sorted(p for p in root.rglob("*") if p.is_file() and p.name != MANIFEST)
    (root / MANIFEST).write_text(
        "".join(f"{hash_file(p)}  {p.relative_to(root).as_posix()}\n" for p in members),
        encoding="ascii",
    )
    pin = hash_file(root / MANIFEST)
    verify_bundle(root, manifest_sha256=pin)
    return pin


@pytest.mark.parametrize(
    "bad",
    [
        "source_ms",
        "reported_gap",
        "missing_observations",
        "changed_observations",
        "brand",
        "score",
        "renamed_id",
        "rejected",
        "measurement",
        "best",
        "threshold",
        "bad_reason",
        "missing_logo",
        "invented_logo",
        "status",
        "skip-type",
        "unbound_report",
        "model-record",
    ],
)
def test_semantically_inconsistent_but_rehashed_v2_package_does_not_supply_attribution(
    tmp_path, bad
):
    options = _case(tmp_path)
    root = options["bundles"][0]
    facts = read_json(root / "facts.json")
    row = facts["frames"][0]
    logo = row["logos"][0]
    if bad == "source_ms":
        row["source_ms"] += 1
    if bad == "reported_gap":
        facts["frames"][1]["gap_before_ms"] = 55
        facts["summary"]["coverage_complete"] = False
    if bad == "missing_observations":
        facts["observations"] = None
    if bad == "changed_observations":
        facts["observations"][0]["candidates"][0]["position"] = 0.4
    if bad == "brand":
        logo["brand_id"] = "B"
    if bad == "score":
        logo["match"]["score"] = 0.2
    if bad == "renamed_id":
        logo["id"] = "other"
    if bad == "rejected":
        logo["reasons"] = ["coverage"]
    if bad == "measurement":
        logo["quality"]["clarity"] = 0.42
    if bad == "best":
        logo["match"]["best_id"] = "B"
    if bad == "threshold":
        facts["models"]["brand"]["threshold"] = 0.99
    if bad == "bad_reason":
        logo["match"]["reason"] = "low_margin"
    if bad == "missing_logo":
        row["logos"] = []
    if bad == "invented_logo":
        row["logos"].append(dict(logo))
    if bad == "status":
        row["brand_status"] = "unknown"
    if bad == "skip-type":
        row["skipped_tiles"] = True
    if bad == "unbound_report":
        facts["report"]["reviews"][0]["operator"] = "replacement"
        facts["report"]["reviews"][0]["after"]["brand_id"] = "A"
        facts["report_sha256"] = digest(facts["report"])
    if bad == "model-record":
        facts["models"]["brand"]["margin"] = 1.5
    facts["summary"]["frames_sha256"] = digest(facts["frames"])
    pin = _rewrite(root, facts)
    doc = read_json(options["plan"])
    doc["samples"][0]["manifest_sha256"] = pin
    _plan(options, doc)
    with pytest.raises(ConfigError):
        audit_events(**options)
    assert not options["target"].exists()


@pytest.mark.parametrize(
    "kind",
    [
        "bundle",
        "truth",
        "result",
        "extra",
        "inside",
        "exists",
        "hardlink",
        "traversal",
        "same-input",
        "network",
    ],
)
def test_pinned_replay_is_read_only_and_cannot_mix_input_and_output(tmp_path, kind):
    options = _case(tmp_path)
    target = options["target"]
    if kind in ("result", "extra"):
        _results(options)
        path = target / "events.json"
        if kind == "result":
            data = read_json(path)
            _category(data)["scenarios"][0]["metrics"]["summary"]["tp"] = 999
            write_json(path, data)
        else:
            (target / "extra").write_text("stop", encoding="utf8")
        options["verify_sha256"] = hash_file(path)
    if kind == "bundle":
        (options["bundles"][0] / "report.md").write_text("changed", encoding="utf8")
    if kind == "truth":
        options["truth"].write_text("{}", encoding="utf8")
    if kind == "inside":
        options["target"] = options["bundles"][0] / "unexpected"
    if kind == "exists":
        target.mkdir()
    if kind == "hardlink":
        (tmp_path / "other").hardlink_to(options["truth"])
    if kind == "traversal":
        options["target"] = tmp_path / "other" / "../out"
    if kind == "same-input":
        options["truth"] = options["plan"]
    if kind == "network":
        options["plan"] = "//not-a-host/share/plan.json"
    before = _pins(tmp_path)
    with pytest.raises(ConfigError):
        audit_events(**options)
    assert _pins(tmp_path) == before


def _vote_fixture(job, frames):
    members = [
        dict(seed=seed, weights_sha256=str(i + 1) * 64, calibration_sha256=str(i + 6) * 64)
        for i, seed in enumerate((137, 42, 2026))
    ]
    job["summary"]["vote_review"] = dict(choice_sha256="f" * 64, members=members)
    job["config"]["vote_review"] = dict(
        choice_sha256="f" * 64,
        members=[
            dict(
                seed=m["seed"],
                board=dict(
                    _detector("board"),
                    weights_sha256=m["weights_sha256"],
                    calibration_sha256=m["calibration_sha256"],
                ),
            )
            for m in members
        ],
    )
    for frame in frames:
        frame["tiles"] = [[0, 0, 100, 16]]
        frame["vote_review"] = dict(
            primary_tiles=0, primary_logos=0, added=1, skipped_tiles=0, ignored_components=0
        )
        logo = frame["logos"][0]
        logo.update(tile_index=0, review_reason="board_vote", vote_coverage=1.0, coverage=0.3)
        logo["quality"]["coverage"] = 0.3
        logo["match"]["reason"] = "vote_review"


def _vote_bundle(tmp_path):
    return _bundle(tmp_path, schedule=[(100, 600, "low"), (600, 1100, "low")], edit=_vote_fixture)


def test_vote_bundle_retains_digest_and_only_reviewed_interval(tmp_path):
    root, spec = _vote_bundle(tmp_path)
    facts = read_json(root / "facts.json")
    assert facts["summary"]["vote_review"]["members"][0]["seed"] == 137
    assert "summary.vote_review.members.2" in (root / "csv/provenance.csv").read_text(
        encoding="utf8"
    )
    assert "三种子补检" in (root / "report.md").read_text(encoding="utf8")
    assert facts["report"]["known_ms"] == 500 and facts["report"]["unknown_ms"] == 500
    truth = _truth()
    truth["source"]["broadcast_id"] = "v1"
    truth["sheets"][0]["clips"][0]["events"][0]["brand_id"] = "B"
    path = tmp_path / "truth.json"
    write_json(path, truth)
    result = positive_coverage(root, path, spec["manifest_sha256"])
    assert result["brands"]["B"]["covered_ms"] == 500
    assert all(v["brand_id"] is None for v in facts["report"]["evidence"].values())


@pytest.mark.parametrize(
    "bad",
    [
        "seed",
        "source",
        "injected",
        "brand",
        "marker",
        "boundary",
        "count",
        "review",
        "evidence",
        "raw",
        "coverage",
    ],
)
def test_rehashed_vote_metadata_and_auto_attribution_rejected(tmp_path, bad):
    root, _ = _vote_bundle(tmp_path)
    facts = read_json(root / "facts.json")
    vote = facts["summary"]["vote_review"]
    frame = facts["frames"][0]
    logo = frame["logos"][0]
    if bad == "seed":
        vote["members"][1]["seed"] = 137
    elif bad == "source":
        vote["members"][0]["weights_sha256"] = "c" * 64
    elif bad == "injected":
        vote["members"][0]["path"] = "hidden"
    elif bad == "brand":
        logo["brand_id"] = logo["match"]["brand_id"] = "B"
    elif bad == "marker":
        logo["match"]["reason"] = "low_score"
    elif bad == "boundary":
        frame["vote_review"]["primary_tiles"] = 1
    elif bad == "count":
        frame["vote_review"]["added"] = 0
    elif bad == "review":
        facts["report"]["reviews"].clear()
    elif bad == "raw":
        facts["observations"][0]["candidates"][0]["brand_id"] = "B"
    elif bad == "coverage":
        logo["coverage"] = 0.8
    else:
        facts["report"]["evidence"][logo["id"]]["brand_id"] = "B"
    facts["summary"]["frames_sha256"] = digest(facts["frames"])
    facts["report_sha256"] = digest(facts["report"])
    with pytest.raises(ValueError, match="补检"):
        _rewrite(root, facts)


def test_vote_config_must_match_exported_evidence(tmp_path):
    def edit(job, frames):
        _vote_fixture(job, frames)
        job["config"]["vote_review"]["choice_sha256"] = "a" * 64

    with pytest.raises(ConfigError):
        _bundle(tmp_path, schedule=[(100, 600, "low")], edit=edit)


def test_gap_context_keeps_unsampled_holes_and_reuses_spanning_frame():
    frames = [
        dict(start_ms=2, end_ms=20, logo_status="no_logo"),
        dict(start_ms=22, end_ms=30, logo_status="detected"),
    ]
    assert _gap_context([[0, 6], [10, 25], [29, 32]], frames) == dict(
        no_logo=14, detected=4, unobserved=6
    )


def test_positive_coverage_unions_placements_and_clips_report_to_positive_only():
    def span(a, b):
        return dict(start_ms=a, end_ms=b)

    assert _positive_coverage(
        [span(0, 10), span(5, 12), span(20, 30)], [span(3, 22), span(24, 35)]
    ) == dict(visible_ms=22, covered_ms=17, missed_ms=5, gaps_ms=[[0, 3], [22, 24]])


@pytest.mark.parametrize("reason", ["edge_review", "uncalibrated", "low_margin", "tie"])
def test_positive_coverage_preserves_report_review_and_skips_rejected(tmp_path, reason):
    def edit(job, frames):
        logo = frames[1]["logos"][0]
        logo["match"]["reason"] = reason
        if reason == "edge_review":
            logo["review_reason"] = "tile_edge"
        frames[1]["logos"].append(
            dict(logo, id="frame:1:logo:1", reasons=["duplicate"], match=None, quality=None)
        )

    root, spec = _bundle(tmp_path, edit=edit)
    truth = _truth()
    truth["source"]["broadcast_id"] = "v1"
    event = truth["sheets"][0]["clips"][0]["events"][0]
    path = tmp_path / "truth.json"
    write_json(path, truth)
    pin = spec["manifest_sha256"]
    result = positive_coverage(root, path, pin)
    assert result["diagnostic_only"] and result["reviews"] == 1
    assert result["brands"]["A"]["missed_ms"] == 800
    event["brand_id"] = "B"
    write_json(path, truth)
    assert positive_coverage(root, path, pin)["brands"]["B"]["gaps_ms"] == [[600, 900]]
    truth["source"]["source_sha256"] = "a" * 64
    write_json(path, truth)
    with pytest.raises(ConfigError):
        positive_coverage(root, path, pin)


@pytest.mark.parametrize("reason", ["edge_review", "unregistered"])
def test_unknown_reason_or_unsubstantiated_edge_never_passes(tmp_path, reason):
    def edit(job, frames):
        frames[1]["logos"][0]["match"]["reason"] = reason

    root, spec = _bundle(tmp_path, edit=edit)
    truth = _truth()
    truth["source"]["broadcast_id"] = "v1"
    path = tmp_path / "truth.json"
    write_json(path, truth)
    with pytest.raises(ConfigError):
        positive_coverage(root, path, spec["manifest_sha256"])


def test_standalone_tool_inspects_runs_and_verifies_without_changing_inputs(tmp_path):
    path = Path(__file__).resolve().parents[2] / "scripts/evaluate_football_events.py"
    spec = spec_from_file_location("events_cli", path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    options = _case(tmp_path)
    runner = CliRunner()
    result = runner.invoke(mod.main, ["inspect", "--truth", str(options["truth"])])
    assert result.exit_code == 0, result.output
    assert hash_file(options["truth"]) in result.output
    focused = _truth()
    focused["source"]["broadcast_id"] = "v1"
    write_json(tmp_path / "focused.json", focused)
    bundle = options["bundles"][0]
    coverage = [
        "coverage",
        "--truth",
        str(tmp_path / "focused.json"),
        "--bundle",
        str(bundle),
        "--manifest-sha256",
        hash_file(bundle / MANIFEST),
    ]
    result = runner.invoke(mod.main, coverage)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["brands"]["A"]["gap_frame_status_ms"] == {"detected": 800}
    assert runner.invoke(mod.main, [*coverage[:-1], "0" * 64]).exit_code != 0
    args = [
        "run",
        "--bundle",
        str(options["bundles"][0]),
        "--truth",
        str(options["truth"]),
        "--plan",
        str(options["plan"]),
        "--plan-sha256",
        options["plan_sha256"],
        "--target",
        str(options["target"]),
    ]
    created = runner.invoke(mod.main, args)
    assert created.exit_code == 0, created.output
    pin = hash_file(options["target"] / "events.json")
    assert pin in created.output
    checked = runner.invoke(mod.main, [*args, "--verify-sha256", pin])
    assert checked.exit_code == 0 and pin in checked.output
    bad = runner.invoke(mod.main, [*args, "--verify-sha256", "f" * 64])
    assert bad.exit_code != 0 and str(tmp_path) not in bad.output

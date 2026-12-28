"""只用合成四角、手工轨迹和内存画面。无真实比赛、网络、权重或训练。"""

import json
import runpy
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.analysis import run_analysis
from pitchside_ads.football.export_verify import digest, verify_bundle
from pitchside_ads.football.exposure import Rules
from pitchside_ads.football.media import MediaReader, MediaSample, MediaStats
from pitchside_ads.football.plugins.brand_dino import BrandMatch
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.track_assignment import _solve
from pitchside_ads.football.track_comparison import TrackFrame, compare_tracks
from pitchside_ads.football.track_replay import replay_tracks
from pitchside_ads.football.tracks import TrackCandidate

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")


def _mark(name, x=0, brand="A", quality=1):
    return TrackCandidate(name, brand, (x, 0, x + 12, 0, x + 12, 6, x, 6), quality)


def _frame(i, *marks, cut=0, start=None, end=None):
    a = i * 100 if start is None else start
    return TrackFrame(i * 3, a, a + 100 if end is None else end, cut, marks)


def _stage(**params):
    stage = "motion-tracks"
    return STAGES.get(stage)(**STAGES.check_params(stage, params, where="fixture"))


def _variant(result, i, name="all_motion"):
    return result["frames"][i]["variants"][name]


def _score(result, name="all_motion"):
    return result["evaluation"][name]["summary"]


def _independent(rows):
    return [
        _frame(i, _mark("a" + str(i), x), _mark("b" + str(i), y)) for i, (x, y) in enumerate(rows)
    ]


def test_crossing_marks_preserve_id_only_with_velocity_and_compare_like_for_like():
    xs = ((0, 20), (6, 14), (12, 8))
    observations = _independent(xs)
    truth = [
        _frame(i, _mark("left-origin", x), _mark("right-origin", y)) for i, (x, y) in enumerate(xs)
    ]
    result = compare_tracks("A", observations, truth)
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert _score(result, "all_iou")["id_switches"] == 2
    assert _score(result)["id_switches"] == 0
    assert _score(result, "all_iou")["matched_segments"] == 4
    assert _score(result)["matched_segments"] == 2
    assert result["motion_minus_iou"]["all"] == {
        "id_switches": -2,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "fragmentations": 0,
        "matched_segments": -2,
    }
    assert _score(result, "brand_iou")["fn"] == _score(result, "brand_motion")["fn"] == 3
    assert _score(result, "all_iou")["fn"] == _score(result)["fn"] == 0
    assert _variant(result, 0, "brand_iou")["points"][0]["candidate_ids"] == ["a0", "b0"]
    assert [m["track_id"] for m in _variant(result, 2, "all_iou")["evaluation"]["matches"]] == [
        2,
        1,
    ]
    assert [m["track_id"] for m in _variant(result, 2)["evaluation"]["matches"]] == [1, 2]
    without_truth = compare_tracks("A", observations)
    assert without_truth["evaluation"] is None and without_truth["motion_minus_iou"] is None
    for i in range(3):
        for mode in result["summary"]:
            before = _variant(without_truth, i, mode)
            assert before["evaluation"] is None
            assert before == {**_variant(result, i, mode), "evaluation": None}


def test_pts_motion_preserves_geometry_and_association_trace_even_below_raw_threshold():
    frames = [
        _frame(0, _mark("m0", 0)),
        _frame(1, _mark("m1", 4), end=300),
        _frame(2, _mark("m2", 12), start=300),
    ]
    truth = [
        _frame(0, _mark("t", 0)),
        _frame(1, _mark("t", 4), end=300),
        _frame(2, _mark("t", 12), start=300),
    ]
    result = compare_tracks("f", frames, truth)
    assert [r["start_ms"] for r in result["frames"]] == [0, 100, 300]
    assert [r["end_ms"] for r in result["frames"]] == [100, 300, 400]
    for group in ("brand", "all"):
        static = _variant(result, 2, group + "_iou")
        motion = _variant(result, 2, group + "_motion")
        assert static["points"][0]["track_id"] == 2
        assert motion["points"][0]["track_id"] == 1
        assert motion["points"][0]["association_iou"] == pytest.approx(0.2)
        assert motion["links"][0]["assignment_iou"] == 1
        assert motion["links"][0]["previous_candidate_id"] == "m1"
        assert motion["predictions"] == [
            {
                "mode": "velocity",
                "track_id": 1,
                "brand_id": "A",
                "candidate_id": "m1",
                "dx": 8,
                "dy": 0,
                "elapsed_ms": 200,
                "history_ms": 100,
            }
        ]
        assert result["motion_minus_iou"][group]["id_switches"] == -1
    assert _variant(result, 2, "all_iou")["links"][0]["reason"] == "below_threshold"


def test_direction_reversal_can_make_velocity_worse():
    frames = [_frame(i, _mark("p", x)) for i, x in enumerate((0, 6, 0))]
    result = compare_tracks("sample", frames, frames)
    assert _score(result)["id_switches"] == 1
    assert _score(result, "all_iou")["id_switches"] == 0
    assert result["motion_minus_iou"]["all"]["id_switches"] == 1
    assert _variant(result, 2)["links"][0]["best_iou"] == 0


@pytest.mark.parametrize(("threshold", "x", "y"), [(0.4, 6, -4), (0.15, 5, -3)])
def test_global_assignment_beats_highest_iou_first_for_count_or_total(threshold, x, y):
    stage = _stage(min_iou=threshold, motion=False)
    stage(0, 100, 0, [_mark("old-a"), _mark("old-b", x)])
    points = stage(100, 200, 0, [_mark("new-x", 2), _mark("new-y", y)])
    assert [(p.candidate_id, p.track_id) for p in points] == [("new-x", 2), ("new-y", 1)]
    assert stage.last_links[0]["assignment_iou"] < stage.last_links[0]["best_iou"]
    assert not any(link["ambiguous"] for link in stage.last_links)


def test_score_ties_and_unmatched_competitor_are_deterministic_and_disclosed():
    results = []
    for first, second in product(permutations("ab"), permutations("cde")):
        frames = [_frame(0, *map(_mark, first)), _frame(1, *map(_mark, second))]
        truth = [_frame(i, _mark("g1"), _mark("g2")) for i in range(2)]
        results.append(compare_tracks("f", frames, truth))
    assert all(r == results[0] for r in results)
    value = results[0]
    links = _variant(value, 1)["links"]
    assert [p["ambiguous"] for p in links] == [True, True, False]
    assert links[-1]["reason"] == "one_to_one"
    assert value["summary"]["all_motion"]["ambiguous_links"] == 2
    assert _score(value)["ambiguous_matches"] == 4
    assert _score(value)["fp"] == 1
    assert _variant(value, 1, "brand_motion")["points"][0]["candidate_id"] == "c"


def test_small_bipartite_graphs_against_exhaustive_cardinality_score_and_ambiguity():
    # 两行三列，枚举空边、半分和满分。逐个检查每条已选边是否在所有最优解中出现。
    for values in product((0, 1, 2), repeat=6):
        graph = {
            i: {j: Fraction(values[3 * i + j], 2) for j in range(3) if values[3 * i + j]}
            for i in range(2)
        }
        choices = []
        for cols in product((None, 0, 1, 2), repeat=2):
            if cols[0] is not None and cols[0] == cols[1]:
                continue
            edges = {(i, j) for i, j in enumerate(cols) if j is not None}
            if all(j in graph[i] for i, j in edges):
                choices.append(((len(edges), sum(graph[i][j] for i, j in edges)), edges))
        best = max(score for score, _ in choices)
        optimal = [edges for score, edges in choices if score == best]
        chosen = list(_solve(graph))
        assert {(p.left, p.right) for p in chosen} in optimal
        for p in chosen:
            assert p.ambiguous == any((p.left, p.right) not in edges for edges in optimal)


def test_unknown_conflicting_brand_empty_cut_and_gap_cannot_reuse_old_id():
    rows = [
        _frame(0, _mark("a")),
        _frame(1, _mark("u", brand=None)),
        _frame(2, _mark("a")),
        _frame(3, _mark("b", brand="B")),
        _frame(4, _mark("a")),
        _frame(5),
        _frame(6, _mark("a")),
        _frame(7, _mark("a"), cut="other"),
        _frame(8, _mark("a"), cut="other", start=950),
    ]
    result = compare_tracks("one", rows)
    assert result["frames"][1]["unknown_ids"] == ["u"]
    assert _variant(result, 1)["predictions"] == []
    for key in result["summary"]:
        sequence = [
            p["track_id"] for row in result["frames"] for p in row["variants"][key]["points"]
        ]
        assert sequence == list(range(1, 8))
    assert [r["shot"] for r in result["frames"]] == [1] * 7 + [2, 3]
    assert _variant(result, 7)["links"][0]["reason"] == "cut"
    assert _variant(result, 8)["links"][0]["reason"] == "gap"
    independent = compare_tracks("two", [_frame(0, _mark("a"))])
    assert _variant(independent, 0)["points"][0]["track_id"] == 1


def test_missed_frames_recovery_switch_and_identity_reset_boundaries():
    frames = [
        _frame(0, _mark("p")),
        _frame(1),
        _frame(2, _mark("p", brand=None)),
        _frame(3, _mark("p")),
        _frame(4, _mark("p")),
        _frame(5, _mark("p")),
        _frame(6, _mark("q", brand="B"), cut=1),
        _frame(7, _mark("q", brand="B"), cut=1, start=850),
    ]
    truth = [_frame(i, _mark("t")) for i in range(4)]
    truth.extend(
        [
            _frame(4),
            _frame(5, _mark("t")),
            _frame(6, _mark("t", brand="B"), cut=1),
            _frame(7, _mark("t", brand="B"), cut=1, start=850),
        ]
    )
    result = compare_tracks("f", frames, truth)
    for key in result["summary"]:
        assert _score(result, key) == {
            "tp": 5,
            "fn": 2,
            "fp": 1,
            "id_switches": 1,
            "matched_segments": 5,
            "fragmentations": 1,
            "truth_count": 7,
            "predicted_count": 6,
            "precision": 5 / 6,
            "recall": 5 / 7,
            "ambiguous_matches": 0,
        }
        assert _variant(result, 1, key)["evaluation"]["missed_truth"] == ["t"]
        assert _variant(result, 3, key)["evaluation"]["matches"][0]["recovered"]
        assert _variant(result, 4, key)["evaluation"]["unmatched_candidates"] == ["p"]
        assert not _variant(result, 5, key)["evaluation"]["matches"][0]["recovered"]
        assert len(result["evaluation"][key]["targets"]) == 4


@pytest.mark.parametrize(
    ("truth", "tp", "fp", "fn", "precision", "recall"),
    [
        ([], 0, 1, 0, 0, None),
        ([_mark("h", brand="B")], 0, 1, 1, 0, 0),
        ([_mark("h", 4)], 1, 0, 0, 1, 1),
        ([_mark("h", 5)], 0, 1, 1, 0, 0),
    ],
)
def test_brand_and_iou_gating_and_explicit_empty_labels(truth, tp, fp, fn, precision, recall):
    result = compare_tracks("v", [_frame(0, _mark("p"))], [_frame(0, *truth)])
    s = _score(result)
    assert (s["tp"], s["fp"], s["fn"], s["precision"], s["recall"]) == (
        tp,
        fp,
        fn,
        precision,
        recall,
    )
    empty = compare_tracks("v", [_frame(0)], [_frame(0)])
    assert _score(empty)["precision"] is _score(empty)["recall"] is None


def test_rotated_shapes_are_not_matched_by_identical_envelopes():
    a = TrackCandidate("a", "A", (0, 1, 1, 0, 10, 9, 9, 10), 0.8)
    b = TrackCandidate("b", "A", (0, 9, 9, 0, 10, 1, 1, 10), 0.8)
    result = compare_tracks("f", [_frame(0, a), _frame(1, b)], [_frame(0, b), _frame(1, a)])
    assert _score(result)["fn"] == 2
    assert _variant(result, 1)["points"][0]["track_id"] == 2
    assert 0 < _variant(result, 1)["links"][0]["best_iou"] < 0.25


@pytest.mark.parametrize(
    "bad",
    [
        (0, 100, 0, ()),
        (100, 100, 0, ()),
        (100, 200, False, ()),
        (100, 200, " ", ()),
        (100, 200, 0, (_mark("x"), _mark("x", brand=None))),
        (100, 200, 0, (_mark("x"), TrackCandidate("y", None, (0,) * 8, 1))),
        (100, 200, 0, (None,)),
    ],
)
def test_rejected_frame_does_not_change_history(bad):
    stage = _stage()
    stage(0, 100, 0, [_mark("a")])
    links = stage.last_links
    with pytest.raises(ConfigError):
        stage(*bad)
    assert stage.last_links == links
    assert stage(100, 200, 0, [_mark("b", 4)])[0].track_id == 1
    assert stage(200, 300, 0, [_mark("c", 8)])[0].track_id == 1
    assert stage.last_predictions[0]["mode"] == "velocity"


@pytest.mark.parametrize(
    "params",
    [{"min_iou": v} for v in [0, -1, 2, True, None, float("nan")]]
    + [{"motion": 1}, {"motion": "true"}, {"bogus": 123}],
)
def test_registry_encodes_only_supported_parameters(params):
    with pytest.raises(ConfigError):
        _stage(**params)


@pytest.mark.parametrize(
    "truth",
    [
        [],
        [_frame(0)],
        [_frame(1), _frame(0)],
        [_frame(0), _frame(1, cut="0")],
        [_frame(0), _frame(1, end=250)],
        [_frame(0), _frame(1, _mark("t", brand=None))],
        [_frame(0, _mark("t")), _frame(1, _mark("t", brand="B"))],
    ],
)
def test_truth_must_cover_all_frames_and_keep_brand_consistent(truth):
    with pytest.raises(ConfigError):
        compare_tracks("f", [_frame(0), _frame(1)], truth)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frames": []},
        {"frames": [_frame(0), _frame(0)]},
        {"frames": [_frame(0), _frame(1, start=50)]},
        {"frames": [_frame(0)], "eval_iou": False},
        {"frames": [_frame(0)], "min_iou": float("inf")},
    ],
)
def test_invalid_inputs(kwargs):
    with pytest.raises(ConfigError):
        compare_tracks("f", **kwargs)


def test_duplicate_manual_ids_and_invalid_cut_or_quad_rejected():
    with pytest.raises(ConfigError):
        _frame(0, _mark("a"), _mark("a"))
    with pytest.raises(ConfigError):
        _frame(0, cut=False)
    with pytest.raises(ConfigError):
        _frame(0, TrackCandidate("x", "A", (0,) * 8, 1))


class _Board:
    task = "segment"

    def predict(self, image, size):
        return np.ones((24, 64), dtype=bool)


class _Logo:
    task = "obb"

    def predict(self, image, size):
        x = (0, 4, 12, 12, 12)[image.getpixel((0, 0))[0]]
        return [{"quad": list(_mark("m", a).quad), "score": 0.9} for a in (x, -5)]


class _Gallery:
    def __init__(self):
        self.count = 0

    def match(self, crops):
        assert len(crops) == 1
        self.count += 1
        if self.count == 4:
            return [BrandMatch("low_margin", score=0.99, best_id="A", second_id="B", margin=0.01)]
        return [BrandMatch("matched", brand_id="A", score=0.94, best_id="A")]

    def evidence(self):
        return {"brands": 2, "references": 3, "threshold": 0.5, "margin": 0.1}


def _bundle(root, *, image=False, gallery=True, change=None, signed=False):
    times = ((0, 100), (100, 300), (300, 400), (400, 500), (500, 600))
    frames = [
        MediaSample(Image.new("RGB", (64, 24), (i, 30, 60)), 3 * i, a, b, 0, i == 4, 0, a)
        for i, (a, b) in enumerate(times)
    ]
    stats = MediaStats(
        "file",
        "pts",
        False,
        5,
        width=64,
        height=24,
        first_ms=0,
        decoded_frames=13,
        sampled_frames=len(frames),
        stop_reason="eof",
    )
    source = (
        {"source": Image.new("RGB", (64, 24))}
        if image
        else {"reader": MediaReader(stats, iter(frames))}
    )
    result = run_analysis(
        media_root=root / "media",
        board=_Board(),
        logo=_Logo(),
        gallery=_Gallery() if gallery else None,
        video_id="broadcast",
        rules=Rules("fixture-v1"),
        source_sha256="f" * 64,
        **source,
    )
    job = {
        "id": "fixture-task",
        "video_id": "broadcast",
        "status": "finished",
        "revision": 2,
        "match_id": "fixture",
        "match_name": "合成足球帧",
        "title": "离线轨迹测试",
        "source_kind": result.summary["media"]["kind"],
        "config": {},
        "summary": result.summary,
        "report": result.report,
        "observations": result.observations,
    }
    if change:
        change(result.frames)
        job["summary"]["frames_sha256"] = digest(result.frames)
    acceptance = None
    if signed:
        helpers = runpy.run_path(str(Path(__file__).with_name("test_report_export.py")))
        acceptance = helpers["_signed"](job)
    info = STAGES.get("report-export")()(
        job, result.frames, root / "media", root / "bundle", acceptance=acceptance
    )
    return {
        "bundle": root / "bundle",
        "manifest_sha256": info["manifest_sha256"],
        "authorization_ref": "synthetic-only",
        "target": root / "result",
    }


def _truth(root):
    facts = read_json(root / "bundle" / "facts.json")
    labels = []
    for row, x in zip(facts["frames"], (0, 4, 12, 12, 12), strict=True):
        labels.append(
            {k: row[k] for k in ("frame_index", "start_ms", "end_ms", "cut_id")}
            | {
                "objects": [
                    {"track_id": "physical", "brand_id": "A", "quad": list(_mark("t", x).quad)}
                ]
            }
        )
    data = {
        "schema": "football-track-truth-v1",
        "video_id": "broadcast",
        "frames_sha256": facts["summary"]["frames_sha256"],
        "frames": labels,
    }
    path = root / "truth.json"
    write_json(path, data)
    return path


def test_synthetic_signed_bundle_is_never_modified_and_bound_to_manual_labels(tmp_path):
    options = _bundle(tmp_path, signed=True)
    root = options["bundle"]
    options["truth"] = _truth(tmp_path)

    def snapshot():
        return {p.relative_to(root): hash_file(p) for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    pin = replay_tracks(**options)
    output = options["target"] / "tracks.json"
    assert pin == hash_file(output)
    report = read_json(output)
    source = report["source"]
    assert source["truth_sha256"] == hash_file(options["truth"])
    assert source["license_ref"] == "synthetic-only"
    assert [r["truth"] for r in report["frames"]] == [
        v["objects"] for v in read_json(options["truth"])["frames"]
    ]
    assert source["acceptance_sha256"] == digest(read_json(root / "facts.json")["acceptance"])
    assert source["different_baseline_frames"] == []
    assert (
        report["scope"] == "tracking_only" and "report" not in report and "acceptance" not in report
    )
    assert _score(report)["id_switches"] == 1
    assert _score(report, "brand_iou")["id_switches"] == 2
    assert _score(report)["fn"] == 1
    assert report["frames"][3]["unknown_ids"] == ["frame:9:logo:0"]
    assert report["frames"][4]["end_estimated"]
    assert all(len(row["candidates"]) == 1 for row in report["frames"])
    assert replay_tracks(**options, verify_sha256=pin) == pin
    with pytest.raises(ConfigError):
        replay_tracks(**options, min_iou=0.4, verify_sha256=pin)
    assert snapshot() == before
    assert (
        verify_bundle(root, manifest_sha256=options["manifest_sha256"])["manifest_sha256"]
        == options["manifest_sha256"]
    )


def test_no_gallery_never_assigns_best_brand_and_does_not_invent_truth(tmp_path):
    options = _bundle(tmp_path, gallery=False)
    replay_tracks(**options)
    result = read_json(options["target"] / "tracks.json")
    assert result["evaluation"] is result["motion_minus_iou"] is None
    assert result["source"]["truth_sha256"] is None
    assert all(len(r["unknown_ids"]) == 1 for r in result["frames"])
    assert all(not v["point_count"] for v in result["summary"].values())


def test_cli_without_labels_and_different_threshold_are_disclosed(tmp_path, capsys):
    options = _bundle(tmp_path)
    main = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts" / "compare_football_tracks.py")
    )["main"]
    args = [
        "--bundle",
        str(options["bundle"]),
        "--target",
        str(options["target"]),
        "--manifest-sha256",
        options["manifest_sha256"],
        "--authorization-ref",
        "fixture",
        "--min-iou",
        "0.15",
    ]
    assert main(args) == 0
    output = options["target"] / "tracks.json"
    assert read_json(output)["source"]["different_baseline_frames"] == [6, 12]
    text = capsys.readouterr().out
    assert "无人工" in text and hash_file(output) in text
    assert main(args) == 1
    assert "结果目录" in capsys.readouterr().err
    assert main([*args, "--verify-sha256", hash_file(output)]) == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0]["logos"][0]["match"].update(reason="low_margin"),
        lambda rows: rows[3]["logos"][0].update(brand_id="A"),
        lambda rows: rows[0]["logos"][0]["match"].update(best_id="B"),
        lambda rows: rows[0]["logos"][0]["match"].update(score=0.2),
        lambda rows: rows[0]["logos"][0].update(quad=[0] * 8),
        lambda rows: rows[0]["logos"][1].update(brand_id="A"),
        lambda rows: rows[0]["logos"].clear(),
        lambda rows: rows[0]["logos"][0].update(id="another"),
    ],
)
def test_even_with_new_pin_inconsistent_candidates_are_refused(tmp_path, change):
    options = _bundle(tmp_path, change=change)
    verify_bundle(options["bundle"], manifest_sha256=options["manifest_sha256"])
    with pytest.raises(ConfigError):
        replay_tracks(**options)
    assert not options["target"].exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data.update(video_id="other"),
        lambda data: data.update(frames_sha256="a" * 64),
        lambda data: data.update(extra="unsupported"),
        lambda data: data["frames"].pop(),
        lambda data: data["frames"][1].update(start_ms=50),
        lambda data: data["frames"][0].pop("objects"),
        lambda data: data["frames"][0]["objects"][0].update(quad=[65, 0, 67, 0, 67, 6, 65, 6]),
        lambda data: data["frames"][0]["objects"][0].update(track_id=" "),
        lambda data: data["frames"][0]["objects"][0].update(track_id="file://other"),
        lambda data: data["frames"][0]["objects"][0].update(unknown="unsupported"),
        lambda data: data["frames"][1]["objects"][0].update(brand_id="B"),
    ],
)
def test_incomplete_or_stale_manual_truth_is_not_counted_as_a_miss(tmp_path, change):
    options = _bundle(tmp_path)
    truth = _truth(tmp_path)
    data = read_json(truth)
    change(data)
    write_json(truth, data)
    with pytest.raises(ConfigError):
        replay_tracks(**options, truth=truth)
    assert not options["target"].exists()


@pytest.mark.parametrize(
    "case",
    ["bad_pin", "no_license", "nested", "tamper", "double_key", "image", "not_local", "rollback"],
)
def test_archive_rejections_are_atomic(tmp_path, case):
    options = _bundle(tmp_path, image=case == "image")
    if case == "bad_pin":
        options["manifest_sha256"] = "e" * 64
    if case == "no_license":
        options["authorization_ref"] = ""
    if case == "nested":
        options["target"] = options["bundle"] / "misplaced"
    if case == "tamper":
        (options["bundle"] / "report.md").write_text("changed", encoding="utf-8")
    if case == "double_key":
        path = _truth(tmp_path)
        path.write_text('{"frames":[],"frames":[]}', encoding="utf-8")
        options["truth"] = path
    if case == "not_local":
        options["bundle"] = Path("//invalid-host/share/input")
    if case == "rollback":
        options["target"] = tmp_path / "x" / ".." / "new"
    with pytest.raises(ConfigError):
        replay_tracks(**options)
    assert not options["target"].exists()


def test_bound_output_refuses_changed_truth_or_changed_result(tmp_path):
    options = _bundle(tmp_path)
    labels = _truth(tmp_path)
    options["truth"] = labels
    pin = replay_tracks(**options)
    saved = labels.read_bytes()
    labels.write_bytes(saved + b" ")
    with pytest.raises(ConfigError):
        replay_tracks(**options, verify_sha256=pin)
    labels.write_bytes(saved)
    output = options["target"] / "tracks.json"
    result = read_json(output)
    result["motion_minus_iou"]["all"]["id_switches"] = 100
    write_json(output, result)
    for expected in (pin, hash_file(output)):
        with pytest.raises(ConfigError):
            replay_tracks(**options, verify_sha256=expected)


def test_missing_opencv_is_reported_without_consuming_frame(monkeypatch):
    from pitchside_ads.eval import logo_obb

    stage = _stage()
    stage(0, 100, 0, [_mark("a")])

    def missing(*_):
        raise ImportError

    with monkeypatch.context() as patch:
        patch.setattr(logo_obb, "_quad", missing)
        with pytest.raises(ConfigError, match="OpenCV"):
            stage(100, 200, 0, [_mark("b")])
    assert stage(100, 200, 0, [_mark("b")])[0].track_id == 1


def test_order_invariant_multi_brand_with_one_unknown_and_change_of_representative():
    frames = [
        _frame(0, _mark("x", quality=0.9), _mark("y", 24, quality=0.1), _mark("b", brand="B")),
        _frame(
            1,
            _mark("x1", quality=0.1),
            _mark("y1", 24, quality=0.9),
            _mark("b1", brand="B"),
            _mark("u", brand=None),
        ),
    ]
    result = compare_tracks("f", frames)
    assert result["summary"]["brand_iou"]["track_count"] == 3
    assert result["summary"]["brand_motion"]["track_count"] == 3
    for name in ("all_motion", "all_iou"):
        variant = _variant(result, 1, name)
        assert {p["candidate_id"]: p["track_id"] for p in variant["points"]} == {
            "b1": 1,
            "x1": 2,
            "y1": 3,
        }
        assert all(p["reason"] == "linked" and not p["ambiguous"] for p in variant["links"])
        assert {p["brand_id"] for p in variant["predictions"]} == {"A", "B"}

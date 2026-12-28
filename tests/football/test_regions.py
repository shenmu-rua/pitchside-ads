"""只使用固定合成足球帧。核对分区几何、时间权重和原签认的独立性。"""

from __future__ import annotations

import importlib
import runpy
from copy import deepcopy
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_yaml
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.analysis import AnalysisConfig, run_analysis
from pitchside_ads.football.export_verify import digest, verify_bundle
from pitchside_ads.football.exposure import Rules
from pitchside_ads.football.media import MediaReader, MediaSample, MediaStats
from pitchside_ads.football.regions import audit_regions
from pitchside_ads.football.registry import STAGES

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")


def _rect(x1=0, y1=0, x2=1, y2=1):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _zone(name, points, mode="include"):
    return {"id": name, "mode": mode, "points": points}


def _rules(*regions, w=10, h=10):
    return {
        "schema": "football-frame-regions-v1",
        "version": "synthetic-v1",
        "width": w,
        "height": h,
        "regions": list(regions),
    }


def _stage():
    key = "board-regions"
    return STAGES.get(key)(**STAGES.check_params(key, {}, where="test"))


def _quad(points, coverage=1, reasons=(), number=0):
    return {
        "id": f"frame:7:logo:{number}",
        "quad": [v for xy in points for v in xy],
        "coverage": coverage,
        "reasons": list(reasons),
    }


def _frame(mask, *logos):
    count = int(mask.sum())
    return {
        "frame_index": 7,
        "width": 10,
        "height": 10,
        "board_pixels": count,
        "area_ratio": count / 100,
        "logos": list(logos),
    }


def test_shared_boundary_and_hole_in_diamond():
    mask = np.ones((10, 10), dtype=bool)
    mask[4:6, 4:6] = False
    diamond = [[5, 0], [10, 5], [5, 10], [0, 5]]
    frame = _frame(mask, _quad(diamond, 0.92), _quad(_rect(-1, 0, 1, 2), 0.5, ["outside_frame"], 1))
    rules = _rules(
        _zone("left", _rect(x2=0.5)),
        _zone("right", _rect(x1=0.5)[::-1]),
        _zone("hole", _rect(0.4, 0.4, 0.5, 0.6), "exclude"),
    )
    before = deepcopy((rules, frame))
    stage = _stage()
    result = stage(stage.prepare(rules), frame, mask)
    assert (rules, frame) == before and mask.sum() == 96
    assert (result["retained"], result["rejected"]) == (1, 1)
    zones = result["regions"]
    assert zones["full"]["board_px"] == zones["effective"]["board_px"] == 96
    assert zones["effective"]["region_px"] == 98
    assert zones["hole"]["board_px"] == 0
    assert zones["left"]["board_px"] == zones["right"]["board_px"] == 48
    assert zones["full"]["candidate_coverage"] == pytest.approx(0.92)
    first, last = result["candidates"]
    assert first["quad_px"] == 50
    assert first["regions"]["left"] == pytest.approx(
        {"quad_in_region_px": 25, "quad_share": 0.5, "visible_px": 23, "coverage": 0.46}
    )
    assert last["regions"]["full"]["coverage"] == 0.5
    assert last["regions"]["right"]["coverage"] == 0


def test_nonconvex_region_can_split_an_intersection_into_two_pieces():
    outline = [[0, 0], [1, 0], [1, 1], [0.8, 1], [0.8, 0.2], [0.2, 0.2], [0.2, 1], [0, 1]]
    stage = _stage()
    mask = np.ones((10, 10), dtype=bool)
    mask[6, 0] = False
    q = _quad(_rect(0, 4, 10, 10), 59 / 60)
    rule = _rules(_zone("arch", outline), _zone("slot", _rect(0.2, 0.2, 0.8, 1)))
    layout = stage.prepare(rule)
    result = stage(layout, _frame(mask, q), mask)
    regions = result["regions"]
    assert regions["arch"]["board_px"] == pytest.approx(51)
    assert regions["slot"]["board_px"] == pytest.approx(48)
    stats = result["candidates"][0]["regions"]
    assert stats["arch"]["visible_px"] == pytest.approx(23)
    assert stats["slot"]["visible_px"] == pytest.approx(36)
    assert stats["effective"]["coverage"] == pytest.approx(59 / 60)
    # 交换顺序可检验凹多边形作裁切窗的有向三角形分解。
    stage.prepare(_rules(*rule["regions"][::-1]))
    for shapes in (
        [rule["regions"][0], _zone("inner", _rect(0.1, 0.1, 0.9, 0.5))],
        [_zone("inner", _rect(0.1, 0.1, 0.9, 0.5)), rule["regions"][0]],
    ):
        with pytest.raises(ConfigError):
            stage.prepare(_rules(*shapes))


@pytest.mark.parametrize("dx", [-0.001, 0, 0.001])
def test_subpixel_boundary_and_exclusion_only(dx):
    stage = _stage()
    mask = np.ones((10, 10), dtype=bool)
    rule = _rules(_zone("omit", _rect(x2=0.5 + dx / 10), "exclude"))
    metrics = stage(stage.prepare(rule), _frame(mask, _quad(_rect(4, 0, 6, 10))), mask)
    effective = metrics["regions"]["effective"]
    assert effective["board_px"] == pytest.approx(50 - 10 * dx)
    assert effective["candidate_coverage"] == pytest.approx((1 - dx) / 2)


def test_noninteger_rectangle_against_independent_pixel_sum():
    def area(mask, x1, y1, x2, y2):
        return sum(
            max(0, min(x + 1, x2) - max(x, x1)) * max(0, min(y + 1, y2) - max(y, y1))
            for y, x in np.argwhere(mask)
        )

    rng = np.random.default_rng(137)
    stage = _stage()
    for _ in range(50):
        mask = rng.random((10, 10)) < 0.6
        x1, x2 = sorted(rng.choice(41, 2, replace=False) / 4)
        y1, y2 = sorted(rng.choice(41, 2, replace=False) / 4)
        a, b = sorted(rng.choice(101, 2, replace=False) / 10)
        c, d = sorted(rng.choice(101, 2, replace=False) / 10)
        source = area(mask, x1, y1, x2, y2)
        q = _quad(_rect(*map(float, (x1, y1, x2, y2))), float(source / ((x2 - x1) * (y2 - y1))))
        layout = stage.prepare(
            _rules(_zone("test", _rect(*map(float, (a / 10, c / 10, b / 10, d / 10)))))
        )
        result = stage(layout, _frame(mask, q), mask)
        assert result["regions"]["test"]["board_px"] == pytest.approx(area(mask, a, c, b, d))
        expected = area(mask, max(x1, a), max(y1, c), min(x2, b), min(y2, d))
        assert result["candidates"][0]["regions"]["test"]["visible_px"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "points",
    [
        [],
        [[0, 0], [1, 1]],
        [*_rect(), [0, 0]],
        _rect(x2=1.01),
        _rect(x1=-0.0001),
        _rect(y2=float("inf")),
        _rect(x1=float("nan")),
        _rect(x1=True),
        [[0, 0], [0, 1], [0, 0.5]],
        [[0, 0], [1, 1], [0, 1], [1, 0]],
        [[0, 0], [1, 0], [1, 1], [0.5, 0], [0, 1]],
        [[0, 0], [1, 0], [0.75, 0], [0.75, 0.5], [0, 1]],
        [[0, 0], [1, 1], ["0", 1]],
    ],
)
def test_reject_invalid_boundary(points):
    with pytest.raises(ConfigError):
        _stage().prepare(_rules(_zone("shape", points)))


@pytest.mark.parametrize(
    "rules",
    [
        _rules(),
        _rules(_zone("full", _rect())),
        _rules(_zone("effective", _rect())),
        _rules(_zone("id", _rect(), "block")),
        _rules(_zone("id", _rect()), h=True),
        _rules(_zone("id", _rect()), w=0),
        _rules(_zone("id", _rect())) | {"source": "other"},
        _rules(_zone("id", _rect())) | {"version": ""},
        _rules(_zone("a", _rect(x2=0.4)), _zone("a", _rect(x1=0.5))),
        _rules(_zone("a", _rect()), _zone("b", _rect()[::-1])),
        _rules(_zone("a", _rect(0.4, 0, 0.6, 1)), _zone("b", _rect(0, 0.4, 1, 0.6))),
        _rules(_zone("a", _rect(x2=0.5)), _zone("b", _rect(x1=0.5 - 1e-10))),
        _rules(_zone("a", _rect(x2=0.5)), _zone("b", _rect(x1=0.5), "exclude")),
        _rules(_zone("a", _rect(x2=0.6)), _zone("b", _rect(x1=0.5), "exclude")),
        _rules(_zone("a", _rect(), "exclude"), _zone("b", _rect(0.2, 0.2, 0.4, 0.4), "exclude")),
    ],
)
def test_reject_ambiguous_rules(rules):
    with pytest.raises(ConfigError):
        _stage().prepare(rules)


@pytest.mark.parametrize(
    "change",
    ["shape", "dtype", "count", "width", "quad", "id", "coverage", "outside", "false_number"],
)
def test_refuse_changed_frame_metadata(change):
    stage = _stage()
    mask = np.ones((10, 10), dtype=bool)
    candidate = _quad(_rect(0, 0, 5, 5))
    frame = _frame(mask, candidate)
    if change == "shape":
        mask = mask[:1]
    if change == "dtype":
        mask = mask.astype(int)
    if change == "count":
        mask[1, 1] = False
    if change == "width":
        frame["width"] = 9
    if change == "quad":
        candidate["quad"] = [0, 0, 5, 5, 0, 5, 5, 0]
    if change == "id":
        candidate["id"] = "frame:9:logo:0"
    if change == "coverage":
        candidate["coverage"] = 0.1
    if change == "outside":
        candidate["quad"][0] = -1
    if change == "false_number":
        candidate["quad"][1] = False
    with pytest.raises(ConfigError):
        stage(stage.prepare(_rules(_zone("all", _rect()))), frame, mask)


class _Board:
    task = "segment"

    def predict(self, image, size):
        which = image.getpixel((0, 0))[0]
        mask = np.zeros((20, 40), dtype=bool)
        if which != 2:
            mask[5:15, 20 if which == 1 else 0 : 40 if which in (0, 1) else 20] = True
        return mask


class _Logo:
    task = "obb"

    def predict(self, image, size):
        return [{"quad": [0, 0, 20, 0, 20, 10, 0, 10], "score": 0.95}]


def _bundle(root, *, image=False, clock=False, empty=False, logo=True, signed=False, change=None):
    """走实际分析和核验包导出接口。唯一的预测来源为上面的固定几何。"""

    def picture(i):
        return Image.new("RGB", (40, 20), (i, 30, 60))

    frames = []
    for i, (a, b, cut, gap) in enumerate(
        (
            (100, 200, 0, 0),
            (200, 500, 0, 0),
            (500, 540, 1, 0),
            (740, 940, 1, 200),
            (940, 1020, 1, 0),
        )
    ):
        frames.append(MediaSample(picture(i), i * 3, a, b, cut, i == 4, gap, None if clock else a))
    stats = MediaStats(
        "stream" if clock else "file",
        "arrival_monotonic" if clock else "pts",
        clock,
        2.0,
        width=40,
        height=20,
        first_ms=100,
        decoded_frames=13,
        sampled_frames=5,
        gaps=1,
        gap_ms=200,
        cuts=1,
        stop_reason="operator_stop" if clock else "eof",
    )
    source = {"source": picture(0)} if image else {"reader": MediaReader(stats, iter(frames))}
    media = root / "media"
    result = run_analysis(
        media_root=media,
        board=_Board(),
        logo=_Logo() if logo else None,
        video_id="broadcast",
        rules=Rules("fixture-v1"),
        source_sha256="f" * 64,
        config=AnalysisConfig(max_evidence_bytes=0 if empty else 1024 * 1024),
        **source,
    )
    job = {
        "id": "fixture-task",
        "video_id": "broadcast",
        "status": "finished",
        "revision": 2,
        "match_id": "fixture",
        "match_name": "合成足球帧",
        "title": "离线几何测试",
        "source_kind": result.summary["media"]["kind"],
        "config": {},
        "summary": result.summary,
        "report": result.report,
        "observations": result.observations,
    }
    if change:
        change(media, job, result.frames)
        job["summary"]["frames_sha256"] = digest(result.frames)
    acceptance = None
    if signed:
        helpers = runpy.run_path(str(Path(__file__).with_name("test_report_export.py")))
        acceptance = helpers["_signed"](job)
    info = STAGES.get("report-export")()(
        job, result.frames, media, root / "bundle", acceptance=acceptance
    )
    control = root / "rules.yaml"
    write_yaml(control, _rules(_zone("left", _rect(x2=0.5)), w=40, h=20))
    return {
        "bundle": root / "bundle",
        "rules": control,
        "manifest_sha256": info["manifest_sha256"],
        "authorization_ref": "synthetic-only",
        "target": root / "result",
    }


def _audit(options):
    pin = audit_regions(**options)
    path = options["target"] / "regions.json"
    assert hash_file(path) == pin
    return read_json(path), pin


def test_authorized_package_replay_preserves_acceptance_and_uses_real_intervals(tmp_path):
    options = _bundle(tmp_path, signed=True)
    original = options["bundle"]

    def snapshot():
        return {p.name + str(p.parent): hash_file(p) for p in original.rglob("*") if p.is_file()}

    before = snapshot()
    result, pin = _audit(options)
    assert result["scope"] == "geometry_only"
    assert result["source"]["acceptance_sha256"] == digest(
        read_json(original / "facts.json")["acceptance"]
    )
    assert "report" not in result and "acceptance" not in result
    total = result["total"]
    assert (total["measured_ms"], total["unobserved_ms"], total["estimated_ms"]) == (640, 200, 80)
    assert total["eligible_frames"] == 4 and total["retained_in_eligible_frames"] == 3
    whole = total["regions"]["full"]
    left = total["regions"]["effective"]
    assert whole["mean_board_px"] == 218.75 and whole["candidate_coverage"] == 1
    assert left["mean_board_px"] == 93.75 and left["delta_mean_board_px"] == -125
    assert left["candidate_coverage"] == 0.5 and left["delta_candidate_coverage"] == -0.5
    assert [v["cut_id"] for v in result["shots"]] == [0, 1, 1]
    assert [(v["start_ms"], v["end_ms"]) for v in result["shots"]] == [
        (100, 500),
        (500, 540),
        (740, 1020),
    ]
    assert [v["state"] for v in result["intervals"]] == [
        "board_in_effective_region",
        "outside_effective_region",
        "no_board",
        "board_in_effective_region",
        "estimated_end",
    ]
    assert result["intervals"][-1]["regions"]["full"]["mean_board_px"] is None
    assert result["frames"][-1]["regions"]["full"]["board_px"] == 200
    assert audit_regions(**options, verify_sha256=pin) == pin
    assert snapshot() == before
    assert (
        verify_bundle(original, manifest_sha256=options["manifest_sha256"])["manifest_sha256"]
        == options["manifest_sha256"]
    )


def test_partial_missing_mask_is_not_a_zero_or_a_time_bridge(tmp_path):
    def omit(media, job, rows):
        row = rows[1]
        summary = job["summary"]
        for key in ("original", "mask", "overlay"):
            summary["evidence_bytes"] -= (media / row[key]).stat().st_size
            row[key] = row[key + "_sha256"] = None
        summary.update(evidence_complete=False, missing_evidence_frames=1)

    result, _ = _audit(_bundle(tmp_path, change=omit))
    total = result["total"]
    assert total["measured_ms"] == 340 and total["missing_mask_ms"] == 300
    assert total["regions"]["full"]["mean_board_px"] == pytest.approx(80000 / 340)
    missing = result["frames"][1]
    assert missing["status"] == "missing_mask" and missing["archived_board_pixels"] == 200
    assert missing["regions"]["full"]["board_px"] is None
    candidate = missing["candidates"][0]
    assert candidate["regions"]["full"]["coverage"] is None
    assert candidate["regions"]["full"]["quad_share"] == 1
    assert result["intervals"][1]["state"] == "missing_mask"


@pytest.mark.parametrize("mode", ["image", "empty", "clock", "no_logo"])
def test_image_unmeasured_clock_missing_or_unsearched(mode, tmp_path):
    result, _ = _audit(
        _bundle(
            tmp_path,
            image=mode == "image",
            empty=mode == "empty",
            clock=mode == "clock",
            logo=mode != "no_logo",
        )
    )
    total = result["total"]
    left = total["regions"]["left"]
    if mode == "image":
        assert not result["shots"] and not result["intervals"]
        assert total["measured_ms"] is None and total["start_ms"] is None
        assert left["mean_board_px"] == 200 and left["candidate_coverage"] == 1
    elif mode == "no_logo":
        assert total["incomplete_search_frames"] == 4 and left["candidate_coverage"] is None
        assert left["mean_board_px"] == 93.75
    else:
        assert total["measured_ms"] == 0 and total["eligible_frames"] == 0
        assert left["candidate_coverage"] is None and left["mean_board_px"] is None
        assert total["missing_mask_ms" if mode == "empty" else "estimated_ms"] == 720


def test_cli_new_target_and_independent_replay(tmp_path, monkeypatch):
    options = _bundle(tmp_path)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    command = importlib.import_module("audit_football_regions")
    cli = CliRunner()
    args = []
    for key, value in options.items():
        args.extend(["--" + key.replace("_", "-"), str(value)])
    result = cli.invoke(command.main, args)
    assert result.exit_code == 0, result.output
    path = options["target"] / "regions.json"
    pin = hash_file(path)
    assert pin in result.output
    assert cli.invoke(command.main, args).exit_code == 1 and hash_file(path) == pin
    assert cli.invoke(command.main, [*args, "--verify-sha256", pin]).exit_code == 0
    assert cli.invoke(command.main, [*args, "--verify-sha256", "e" * 64]).exit_code == 1
    write_yaml(options["rules"], _rules(_zone("left", _rect(x2=0.4)), w=40, h=20))
    assert cli.invoke(command.main, [*args, "--verify-sha256", pin]).exit_code == 1
    assert hash_file(path) == pin


@pytest.mark.parametrize(
    "kind",
    [
        "nonbinary",
        "bad_png_mode",
        "pixel_count",
        "coverage",
        "wrong_quad",
        "status",
        "gap",
        "candidate_binding",
    ],
)
def test_reject_inconsistent_measurements_even_under_a_matching_manifest(tmp_path, kind):
    def change(media, job, rows):
        frame = rows[1]
        if kind in ("nonbinary", "bad_png_mode"):
            path = media / frame["mask"]
            old = path.stat().st_size
            replacement = Image.new("L" if kind == "nonbinary" else "RGB", (40, 20), 7)
            replacement.save(path)
            frame["mask_sha256"] = hash_file(path)
            job["summary"]["evidence_bytes"] += path.stat().st_size - old
        if kind == "pixel_count":
            frame["board_pixels"] += 1
            frame["area_ratio"] = frame["board_pixels"] / 800
        if kind == "coverage":
            frame["logos"][0]["coverage"] = 0.5
        if kind == "wrong_quad":
            frame["logos"][0]["quad"] = [20, 5, 40, 15, 20, 15, 40, 5]
        if kind == "gap":
            frame["gap_before_ms"] = 1
        if kind == "status":
            frame["logo_status"] = "no_logo"
        if kind == "candidate_binding":
            frame["logos"][0]["reasons"] = ["too_small"]
            frame["logo_status"] = "rejected"

    options = _bundle(tmp_path, change=change)
    verify_bundle(options["bundle"], manifest_sha256=options["manifest_sha256"])
    with pytest.raises(ConfigError):
        audit_regions(**options)
    assert not options["target"].exists()


@pytest.mark.parametrize(
    "kind",
    ["auth", "auth_path", "pin", "missing_pin", "tamper", "inside", "size", "unknown_target"],
)
def test_audit_closed_on_missing_authorization_or_changed_archive(tmp_path, kind):
    options = _bundle(tmp_path)
    if kind == "auth":
        options["authorization_ref"] = ""
    if kind == "auth_path":
        options["authorization_ref"] = "../other"
    if kind == "pin":
        options["manifest_sha256"] = "a" * 64
    if kind == "missing_pin":
        options["manifest_sha256"] = None
    if kind == "inside":
        options["target"] = options["bundle"] / "bad"
    if kind == "size":
        write_yaml(options["rules"], _rules(_zone("a", _rect())))
    if kind == "tamper":
        path = options["bundle"] / "frames" / "000000000" / "mask.png"
        with path.open("ab") as stream:
            stream.write(b"wrong")
    if kind == "unknown_target":
        options["verify_sha256"] = "f" * 64
    with pytest.raises(ConfigError):
        audit_regions(**options)
    assert not options["target"].exists()


def test_replay_rejects_changed_content_with_a_fresh_output_hash(tmp_path):
    from pitchside_ads.common.fileio import write_json

    options = _bundle(tmp_path)
    result, _ = _audit(options)
    path = options["target"] / "regions.json"
    result["total"]["regions"]["full"]["mean_board_px"] += 1
    write_json(path, result)
    changed = hash_file(path)
    with pytest.raises(ConfigError, match="重算结果"):
        audit_regions(**options, verify_sha256=changed)
    assert hash_file(path) == changed


def test_all_excluded_and_no_candidates_are_not_the_same_as_missing():
    stage = _stage()
    layout = stage.prepare(_rules(_zone("all", _rect(), "exclude")))
    mask = np.ones((10, 10), dtype=bool)
    raw = stage(layout, _frame(mask, _quad(_rect(1, 1, 9, 9))), mask)
    assert (
        raw["regions"]["effective"]["board_px"]
        == raw["regions"]["effective"]["candidate_coverage"]
        == 0
    )
    empty = stage(layout, _frame(mask), mask)
    assert empty["regions"]["effective"]["candidate_coverage"] is None
    missing = stage(layout, _frame(mask), None)
    assert missing["regions"]["effective"]["board_px"] is None
    assert not empty["candidates"]


def test_zero_area_contact_with_diagonal_and_nested_exclusion():
    stage = _stage()
    a = _zone("a", [[0, 0], [1, 0], [0, 1]])
    b = _zone("b", [[0, 1], [1, 0], [1, 1]])
    omit = _zone("omit", [[0.5, 0], [1, 0], [0.5, 0.5]], "exclude")
    layout = stage.prepare(_rules(a, b, omit))
    mask = np.ones((10, 10), dtype=bool)
    frame = _frame(mask, _quad(_rect(0, 0, 10, 10)))
    result = stage(layout, frame, mask)
    assert result["regions"]["effective"]["board_px"] == pytest.approx(87.5)
    assert result["regions"]["effective"]["candidate_coverage"] == pytest.approx(0.875)
    assert result["regions"]["a"]["board_px"] == result["regions"]["b"]["board_px"] == 50
    with pytest.raises(ConfigError):
        stage.prepare(_rules(a, b, _zone("bad", _rect(0.4, 0.4, 0.6, 0.6), "exclude")))


def test_moving_rotated_quad_uses_continuous_areas_without_toggling_a_candidate():
    stage = _stage()
    layout = stage.prepare(_rules(_zone("a", _rect(x2=0.5)), _zone("b", _rect(x1=0.5))))
    coverage = []
    mask = np.ones((10, 10), dtype=bool)
    for dx in (-0.125, 0, 0.125):
        # 菱形半对角线为 4，横移 d 扫过的中央条带面积为 8d - d²。
        corners = [[5 + dx, 1], [9 + dx, 5], [5 + dx, 9], [1 + dx, 5]]
        row = _frame(mask, _quad(corners[::-1]))
        metrics = stage(layout, row, mask)
        assert metrics["retained"] == 1 and not metrics["rejected"]
        a, b = (metrics["regions"][name]["candidate_coverage"] for name in ("a", "b"))
        assert a + b == pytest.approx(1)
        assert a == pytest.approx((16 - 8 * dx + dx * abs(dx)) / 32)
        coverage.append(a)
    assert coverage[0] > 0.5 > coverage[2]


def test_synthetic_clock_never_certifies_observed_time(tmp_path):
    def synthetic(media, job, frames):
        job["summary"]["media"]["time_base"] = "synthetic"

    result, _ = _audit(_bundle(tmp_path, change=synthetic))
    assert result["source"]["time_base"] == "synthetic"
    assert result["total"]["measured_ms"] == 0 and result["total"]["estimated_ms"] == 720
    assert result["frames"][0]["regions"]["full"]["board_px"] == 400
    assert result["total"]["regions"]["left"]["mean_board_px"] is None

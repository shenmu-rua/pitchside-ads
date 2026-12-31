"""无权重、无网络。合成帧通过真实的足球阶段注册表。"""

import hashlib
import json
from dataclasses import asdict, replace
from threading import Event

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.football.analysis import AnalysisCancelled, AnalysisConfig, run_analysis
from pitchside_ads.football.exposure import Candidate, Observation, Rate, Review, Rules
from pitchside_ads.football.media import (
    DecodedFrame,
    MediaReader,
    MediaSample,
    MediaStats,
    stream_source,
)
from pitchside_ads.football.plugins import media_sampler
from pitchside_ads.football.plugins.brand_dino import BrandMatch
from pitchside_ads.football.registry import STAGES

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
SOURCE = "c" * 64
RULES = Rules(min_clarity=0, min_duration_ms=1)
RATES = (Rate(0, 10000, "99.95"),)
MATCH = BrandMatch("matched", brand_id="A", score=0.94, best_id="A")
UNKNOWN = BrandMatch("low_margin", best_id="B", score=0.99, second_id="A", margin=0.001)


def picture():
    pixels = np.full((40, 96, 3), 15, dtype="uint8")
    pixels[:, 1::4] = 220
    return Image.fromarray(pixels)


class Board:
    task = "segment"

    def __init__(self, visible=True):
        self.visible = visible

    def predict(self, image, size):
        assert image.size == size and image.mode == "RGB"
        mask = np.zeros((size[1], size[0]), dtype=bool)
        if self.visible:
            mask[8:32, 4:92] = True
        return mask


class Logo:
    task = "obb"

    def __init__(self, count=1):
        self.count = count
        self.calls = 0

    def predict(self, image, size):
        self.calls += 1
        assert image.size == size
        return [
            {"quad": [x, 4, x + 20, 4, x + 20, 19, x, 19], "score": 0.61}
            for x in (5, 51, -5)[: self.count]
        ]


class Gallery:
    def __init__(self, *matches):
        self.matches = list(matches)
        self.calls = 0

    def match(self, crops):
        self.calls += 1
        assert all(c.mode == "RGB" for c in crops)
        return self.matches

    def evidence(self):
        return {"brands": 2, "references": 3, "threshold": 0.5, "margin": 0.1}


def _sample(i, *, start=None, cut=0, gap=0):
    ms = 500 * i if start is None else start
    return MediaSample(picture(), i * 5, ms, ms + 500, cut, False, gap, ms)


def _reader(*samples, **stats):
    values = dict(
        kind="file",
        time_base="opencv_pos_msec",
        clock_estimated=False,
        sample_fps=2.0,
        sampled_frames=len(samples),
        declared_frames=len(samples) * 5,
        decoded_frames=len(samples) * 5,
        stop_reason="eof",
        first_ms=0,
        width=96,
        height=40,
    )
    values.update(stats)
    return MediaReader(MediaStats(**values), iter(samples))


def _run(root, **kwargs):
    if "source" not in kwargs and "reader" not in kwargs:
        kwargs["reader"] = _reader(_sample(0))
    defaults = dict(
        board=Board(),
        video_id="broadcast",
        rules=RULES,
        media_root=root,
        rates=RATES,
        source_sha256=SOURCE,
    )
    return run_analysis(**(defaults | kwargs))


def test_edge_review_never_credits_even_a_matched_brand(tmp_path):
    class EdgeLogo(Logo):
        def predict(self, image, size):
            return [{"score": 0.95, "quad": [-1, 4, 19, 4, 19, 19, -1, 19]}]

    result = _run(
        tmp_path,
        logo=EdgeLogo(),
        gallery=Gallery(MATCH),
        config={"board_logos": {"edge_review": True}},
    )
    row = result.frames[0]
    item = row["logos"][0]
    assert item["review_reason"] == "tile_edge"
    assert item["match"]["best_id"] == "A"
    assert item["match"]["reason"] == "edge_review"
    assert item["brand_id"] is item["match"]["brand_id"] is None
    assert row["brand_status"] == "unknown"
    assert not result.report["brands"]
    assert result.report["unknown_ms"] == 500


VOTE_CONFIG = {"board_visibility": {"min_area_ratio": 0.001}}


class NarrowBoard(Board):
    def predict(self, image, size):
        mask = super().predict(image, size)
        mask[:, 44:] = False
        return mask


class Vote:
    def __init__(self):
        self.calls = 0

    def predict(self, image, primary_raw_mask, visibility):
        self.calls += 1
        assert visibility.min_area_ratio == 0.001
        assert np.array_equal(primary_raw_mask, NarrowBoard().predict(image, image.size))
        # 原地扩展也不得污染主证据。
        primary_raw_mask[8:32, 44:92] = True
        primary_raw_mask[0, 0] = True
        return primary_raw_mask

    def evidence(self):
        return {"choice_sha256": "c" * 64}


def test_vote_only_appends_preserving_original_geometry_and_credit(tmp_path):
    class SeparateBatches(Gallery):
        def match(self, crops):
            assert len(crops) == 1
            return super().match(crops)

    def execute(path, gallery, vote):
        return _run(
            path,
            board=NarrowBoard(),
            logo=Logo(count=2),
            gallery=gallery,
            config=VOTE_CONFIG,
            vote_review=vote,
        )

    baseline = execute(tmp_path / "original", SeparateBatches(MATCH), None)
    vote = Vote()
    gallery = SeparateBatches(MATCH)
    result = execute(tmp_path / "extra", gallery, vote)
    _roundtrip(result)
    assert vote.calls == 1 and gallery.calls == 2
    assert "vote_review" not in baseline.summary and "vote_review" not in baseline.frames[0]
    assert result.summary["vote_review"] == vote.evidence()
    row = result.frames[0]
    original = baseline.frames[0]
    assert row["vote_review"] == dict(
        primary_tiles=1, primary_logos=2, added=1, skipped_tiles=0, ignored_components=1
    )
    assert row["logos"][:2] == original["logos"]
    assert row["tiles"][:1] == original["tiles"] and row["tiles"][1] == [4, 8, 92, 32]
    assert row["tracks"] == original["tracks"]
    assert row["mask_sha256"] == original["mask_sha256"]
    assert result.report["brands"] == baseline.report["brands"]
    assert result.observations[0]["candidates"][:1] == baseline.observations[0]["candidates"]
    assert row["brand_status"] == "mixed" and row["ignored_components"] == 1
    extra = row["logos"][2]
    assert extra["id"] == "frame:0:logo:2" and extra["tile_index"] == 1
    assert extra["review_reason"] == "board_vote" and extra["match"]["reason"] == "vote_review"
    assert extra["brand_id"] is extra["match"]["brand_id"] is None
    assert extra["match"]["best_id"] == "A"
    assert extra["vote_coverage"] == 1 and extra["coverage"] == extra["quality"]["coverage"] == 0
    assert result.observations[0]["candidates"][1]["brand_id"] is None


def test_vote_without_primary_candidate_never_creates_exposure(tmp_path):
    class SupplementOnly(Logo):
        def predict(self, image, size):
            return super().predict(image, size)[1:] if size[0] > 40 else []

    result = _run(
        tmp_path,
        board=NarrowBoard(),
        logo=SupplementOnly(count=2),
        gallery=Gallery(MATCH),
        config=VOTE_CONFIG,
        vote_review=Vote(),
    )
    _roundtrip(result)
    row = result.frames[0]
    assert row["vote_review"]["primary_logos"] == 0 and row["vote_review"]["added"] == 1
    assert row["logo_status"] == "detected" and row["brand_status"] == "unknown"
    assert not row["tracks"] and not result.report["brands"]
    assert result.report["unknown_ms"] == 500


def test_vote_detail_only_matches_never_create_billable_exposure(tmp_path):
    class DetailLogo(Logo):
        def predict(self, image, size):
            self.calls += 1
            if size == (44, 36) and self.calls == 5:
                return [{"quad": [5, 8, 25, 8, 25, 24, 5, 24], "score": 0.93}]
            return []

    result = _run(
        tmp_path,
        board=NarrowBoard(),
        logo=DetailLogo(),
        gallery=Gallery(MATCH),
        config=VOTE_CONFIG | {"board_logos": {"detail_recheck": True}},
        vote_review=Vote(),
    )
    _roundtrip(result)
    row = result.frames[0]
    assert row["vote_review"]["primary_logos"] == 0 and row["vote_review"]["added"] == 1
    (extra,) = row["logos"]
    assert extra["tile_index"] == 4 and extra["review_reason"] == "board_vote"
    assert extra["match"]["reason"] == "vote_review"
    assert extra["vote_coverage"] == 1 and extra["coverage"] == 0
    assert extra["brand_id"] is extra["match"]["brand_id"] is None
    assert not row["tracks"] and not result.report["brands"]
    assert result.report["unknown_ms"] == 500


def test_vote_skip_invisible_and_reject_invalid_payload(tmp_path):
    vote = Vote()
    args = dict(logo=Logo(), gallery=Gallery(MATCH), config=VOTE_CONFIG, vote_review=vote)
    result = _run(tmp_path / "hidden", board=Board(False), **args)
    assert not any(result.frames[0]["vote_review"].values()) and not vote.calls
    for key in ["logo", "gallery", "config"]:
        with pytest.raises(ConfigError, match="栏面补检"):
            _run(tmp_path / key, **(args | {key: None}))
    vote.predict = lambda *a: np.zeros((1, 1), bool)
    with pytest.raises(ConfigError, match="栏面补检"):
        _run(tmp_path / "bad", **args)
    assert not (tmp_path / "bad" / "frames").exists()


def test_vote_empty_consensus_cannot_erase_primary_results(tmp_path):
    vote = Vote()
    vote.predict = lambda image, mask, gate: np.zeros_like(mask)
    args = dict(logo=Logo(), gallery=Gallery(MATCH), config=VOTE_CONFIG)
    original = _run(tmp_path / "original", **args)
    rerun = _run(tmp_path / "rerun", vote_review=vote, **args)
    assert rerun.frames[0]["vote_review"]["added"] == 0
    assert rerun.frames[0]["logos"] == original.frames[0]["logos"]
    assert rerun.frames[0]["tracks"] == original.frames[0]["tracks"]
    assert rerun.report == original.report


def test_vote_credit_requires_explicit_review_and_original_quality(tmp_path):
    class Partial(Logo):
        def predict(self, image, size):
            if size[0] <= 40:
                return []
            return [{"quad": [30, 4, 50, 4, 50, 19, 30, 19], "score": 0.93}]

    result = _run(
        tmp_path,
        board=NarrowBoard(),
        logo=Partial(),
        gallery=Gallery(MATCH),
        config=VOTE_CONFIG,
        vote_review=Vote(),
    )
    assert not result.report["brands"]
    (raw,) = result.observations
    candidate = Candidate(**raw["candidates"][0])
    assert candidate.area_ratio == pytest.approx(10 * 15 / (96 * 40))
    obs = Observation(**(raw | {"candidates": [candidate]}))
    review = Review(candidate.id, 100, 400, "B", "operator", "核对原图")
    revised = STAGES.get("exposure")()("broadcast", [obs], RULES, reviews=[review], rates=RATES)
    (brand,) = revised["brands"]
    assert brand["brand_id"] == "B" and brand["duration_ms"] == 300
    assert revised["evidence"][candidate.id]["brand_id"] is None


def _roundtrip(result):
    payload = asdict(result)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert (
        hashlib.sha256(canonical_json(result.frames).encode("utf-8")).hexdigest()
        == result.summary["frames_sha256"]
    )
    observations = []
    for row, frame in zip(result.observations, result.frames, strict=True):
        assert row["cut_id"] == str(frame["cut_id"])
        assert row["board_visible"] is (frame["board_pixels"] > 0)
        candidates = [Candidate(**item) for item in row["candidates"]]
        for candidate in candidates:
            assert candidate.evidence_ref == f"frame:{frame['frame_index']}"
        observations.append(Observation(**(row | {"candidates": candidates})))
    assert STAGES.get("exposure")()("broadcast", observations, RULES, rates=RATES) == result.report


@pytest.mark.parametrize("ratio", [True, 0, -1, 1.1, float("nan"), float("inf"), "1"])
def test_board_visibility_invalid_ratios(ratio):
    with pytest.raises(ConfigError):
        STAGES.get("board-visibility")(min_area_ratio=ratio)


def test_visibility_checks_counts_and_inclusive_boundary():
    gate = STAGES.get("board-visibility")(min_area_ratio=0.001)
    assert not gate(0, 1000)
    assert not gate(1, 1001)
    assert gate(1, 1000)
    for bad in [(-1, 1), (0, 0), (2, 1), (True, 1), (1, 2.0)]:
        with pytest.raises(ConfigError):
            gate(*bad)


@pytest.mark.parametrize("ratio,visible", [(None, True), (0.55, True), (0.56, False)])
def test_board_visibility_controls_evidence_timing_and_inference(tmp_path, ratio, visible):
    logo = Logo()
    gallery = Gallery(MATCH)
    gate = None if ratio is None else {"min_area_ratio": ratio}
    result = _run(
        tmp_path,
        logo=logo,
        gallery=gallery,
        config=AnalysisConfig(board_visibility=gate, calibrated=True),
    )
    _roundtrip(result)
    row = result.frames[0]
    assert ("board_visibility" in row) == (ratio is not None)
    assert result.summary["calibrated"] == (ratio is None)
    if ratio is not None:
        assert row["board_visibility"] == {
            "min_area_ratio": ratio,
            "filtered": not visible,
            "raw_pixels": 2112,
        }
    assert logo.calls == gallery.calls == int(visible)
    assert result.report["observed_ms"] == 500
    assert result.report["board_visible_ms"] == result.report["known_ms"] == 500 * visible
    assert row["board_visible"] is visible
    with Image.open(tmp_path / row["mask"]) as mask:
        assert np.count_nonzero(mask) == row["board_pixels"] == 2112 * visible


def test_area_union_two_marks_one_brand_and_atomic_evidence(tmp_path):
    progress = []
    result = _run(
        tmp_path,
        reader=_reader(_sample(0), _sample(1)),
        logo=Logo(3),
        gallery=Gallery(MATCH, MATCH),
        on_progress=lambda **p: progress.append(p),
        config=AnalysisConfig(calibrated=True),
    )
    _roundtrip(result)
    assert result.summary["board_visible_ms"] == result.report["board_visible_ms"] == 1000
    assert result.summary["board_visible_seconds"] == 1
    assert result.report["known_ms"] == 1000
    assert result.report["unknown_ms"] == 0
    assert len(result.report["evidence"]) == 4
    assert result.report["brands"][0]["duration_ms"] == 1000
    assert result.report["brands"][0]["valuation"]["kind"] == "scenario"
    assert result.summary["calibrated"] and result.summary["coverage_complete"]
    assert result.summary["evidence_complete"]
    assert [x["processed_frames"] for x in progress] == [1, 2]
    assert [x["processed_ms"] for x in progress] == [500, 1000]
    assert [x["progress_ratio"] for x in progress] == [0.1, 0.6]
    assert result.frames[1]["original"] == "frames/000000005/original.jpg"
    for row in result.frames:
        assert row["board_pixels"] == 24 * 88
        assert row["area_ratio"] == 24 * 88 / (40 * 96)
        assert row["tracks"][0]["track_id"] == 1
        assert row["logos"][2]["reasons"] and row["logos"][2]["match"] is None
        assert row["logos"][0]["score"] == 0.61
        assert row["logos"][0]["quad"][:2] == [9, 12]
        assert (
            row["logos"][0]["match"]["score"]
            == result.observations[0]["candidates"][0]["score"]
            == 0.94
        )
        for key in ("original", "overlay", "mask"):
            path = tmp_path / row[key]
            assert hash_file(path) == row[key + "_sha256"]
            with Image.open(path) as im:
                assert im.size == (96, 40)
                if key == "mask":
                    assert np.array_equal(np.asarray(im), Board().predict(picture(), im.size) * 255)
    assert (
        sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
        == result.summary["evidence_bytes"]
    )


@pytest.mark.parametrize(
    ("visible", "count", "mode", "status", "brand", "unknown_ms", "unsearched_ms"),
    [
        (False, 1, "known", "no_board", "no_board", 0, 0),
        (True, None, "none", "no_model", "no_logo_model", 0, 500),
        (True, 0, "known", "no_logo", "no_logo", 0, 0),
        (True, 1, "none", "detected", "no_gallery", 0, 500),
        (True, 1, "empty", "detected", "no_gallery", 0, 500),
        (True, 1, "reject", "detected", "unknown", 500, 0),
        (True, 1, "known", "detected", "recognized", 0, 0),
        (True, 2, "mixed", "detected", "mixed", 500, 0),
    ],
)
def test_status_and_first_choice_is_never_a_brand(
    tmp_path, visible, count, mode, status, brand, unknown_ms, unsearched_ms
):
    logo = None if count is None else Logo(count)
    galleries = {
        "known": Gallery(MATCH),
        "none": None,
        "empty": STAGES.get("brand-dino")(),
        "reject": Gallery(UNKNOWN),
        "mixed": Gallery(UNKNOWN, MATCH),
    }
    result = _run(tmp_path, board=Board(visible), logo=logo, gallery=galleries[mode])
    _roundtrip(result)
    row = result.frames[0]
    assert row["logo_status"] == status
    assert row["brand_status"] == brand
    assert result.summary["unknown_brand_ms"] == unknown_ms
    assert result.summary["unsearched_ms"] == unsearched_ms
    assert result.summary["board_visible_ms"] == (500 if visible else 0)
    if not visible:
        assert logo.calls == 0
    if mode in {"reject", "mixed"}:
        assert row["logos"][0]["match"]["best_id"] == "B"
        assert row["logos"][0]["brand_id"] is None
    assert [b["brand_id"] for b in result.report["brands"]] == (
        ["A"] if brand in {"recognized", "mixed"} else []
    )
    assert not result.summary["calibrated"]


def test_picture_has_matches_but_never_duration_or_price(tmp_path):
    result = _run(tmp_path, source=picture().convert("L"), logo=Logo(), gallery=Gallery(MATCH))
    assert result.observations == []
    assert result.report == STAGES.get("exposure")()("broadcast", [], RULES)
    assert result.summary["media"]["kind"] == "image"
    assert result.summary["board_visible_seconds"] == 0
    assert result.summary["board_visible_frames"] == 1
    (row,) = result.frames
    assert row["end_ms"] == row["start_ms"] == row["frame_index"] == 0
    assert row["logos"][0]["brand_id"] == "A"
    assert not row["tracks"]


def test_cuts_and_gaps_reset_tracks_and_intervals(tmp_path):
    samples = _reader(_sample(0), _sample(1, cut=1), _sample(2, cut=1, start=1800, gap=800))
    result = _run(tmp_path, reader=samples, logo=Logo(), gallery=Gallery(MATCH))
    _roundtrip(result)
    assert [f["tracks"][0]["track_id"] for f in result.frames] == [1, 2, 3]
    assert result.report["brands"][0]["count"] == 3
    assert result.report["observed_ms"] == result.summary["board_visible_ms"] == 1500
    assert result.summary["gaps"] == 1 and result.summary["gap_ms"] == 800
    assert not result.summary["coverage_complete"]


def test_exact_evidence_budget_and_missing_is_explicit(tmp_path):
    size = _run(tmp_path / "known").summary["evidence_bytes"]
    for budget, retained in ((0, 0), (size - 1, 0), (size, 1)):
        root = tmp_path / str(budget)
        result = _run(
            root, reader=_reader(_sample(0), _sample(1)), config={"max_evidence_bytes": budget}
        )
        assert result.summary["evidence_bytes"] == size * retained
        assert not result.summary["evidence_complete"]
        assert result.summary["missing_evidence_frames"] == 2 - retained
        assert len(list(root.rglob("*.jpg"))) == retained * 2
        assert any("预算" in s for s in result.summary["limitations"])
        assert result.summary["board_visible_ms"] == 1000
        for key in ("original", "overlay", "mask"):
            assert result.frames[-1][key] is result.frames[-1][key + "_sha256"] is None


@pytest.mark.parametrize("kind", ["stream", "file"])
def test_source_through_registered_sampler(monkeypatch, tmp_path, kind):
    terminated = []

    def decode(source, stats, stop, **options):
        assert options["timeout_ms"] == 1000
        stats.first_ms = 0
        stats.nominal_fps = 5.0
        stats.width, stats.height = 96, 40
        try:
            for i, ms in enumerate((0, 200, 400, 600)):
                stats.last_ms = ms
                stats.decoded_frames += 1
                yield DecodedFrame(np.asarray(picture())[:, :, ::-1].copy(), i, ms, ms, False)
            stats.stop_reason = "disconnected" if kind == "stream" else "eof"
        finally:
            terminated.append(True)

    monkeypatch.setattr(media_sampler, "decode_media", decode)
    source = (
        stream_source("studio", {"studio": "rtsp://studio.invalid/demo"})
        if kind == "stream"
        else tmp_path / "game.avi"
    )
    result = _run(
        tmp_path, source=source, config={"media": {"sample_fps": 2.0, "timeout_ms": 1000}}
    )
    assert terminated == [True]
    assert result.summary["media"]["kind"] == kind
    assert result.summary["coverage_complete"] is (kind == "file")
    assert result.report["observed_ms"] == (600 if kind == "stream" else 800)
    assert result.frames[-1]["end_estimated"] is (kind == "file")
    assert "studio.invalid" not in canonical_json(asdict(result))
    assert "game.avi" not in canonical_json(asdict(result))
    _roundtrip(result)


@pytest.mark.parametrize(
    "fault",
    [
        "overlap",
        "duplicate",
        "dimension",
        "count",
        "match",
        "empty",
        "bad_stop",
        "stage",
        "reader_config",
        "url",
        "both",
        "no_source",
        "failed",
    ],
)
def test_invalid_input_does_not_publish(tmp_path, fault):
    kwargs = {}
    if fault == "overlap":
        kwargs["reader"] = _reader(_sample(0), _sample(1, start=1))
    elif fault == "duplicate":
        kwargs["reader"] = _reader(_sample(0), replace(_sample(1), frame_index=0))
    elif fault == "dimension":
        board = Board()
        board.predict = lambda image, size: np.zeros((1, 1), dtype=bool)
        kwargs["board"] = board
    elif fault == "count":
        kwargs["reader"] = _reader(_sample(0), sampled_frames=2)
    elif fault == "match":
        kwargs.update(logo=Logo(2), gallery=Gallery(MATCH))
    elif fault == "empty":
        kwargs["reader"] = _reader()
    elif fault == "bad_stop":
        kwargs["reader"] = _reader(_sample(0), stop_reason="running")
    elif fault == "stage":
        kwargs["config"] = {"board_logos": {"no_such_param": 1}}
    elif fault == "reader_config":
        kwargs["config"] = {"media": {"sample_fps": 1}}
    elif fault == "url":
        kwargs["source"] = "rtsp://unregistered.invalid"
    elif fault == "both":
        kwargs.update(reader=_reader(_sample(0)), source=picture())
    elif fault == "no_source":
        kwargs["source"] = None
    elif fault == "failed":

        def broken(**kwargs):
            raise ConfigError("写进度失败")

        kwargs["on_progress"] = broken
    with pytest.raises(ConfigError):
        _run(tmp_path, **kwargs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("when", ["start", "reader", "progress"])
def test_cancel_does_not_commit_partial_evidence(tmp_path, when):
    stop = Event()
    if when == "start":
        stop.set()

    def callback(**state):
        if when == "progress":
            assert state["processed_frames"] == 1
            stop.set()

    reader = _reader(_sample(0), _sample(1), stop_reason="stopped" if when == "reader" else "eof")
    with pytest.raises(AnalysisCancelled):
        _run(tmp_path, reader=reader, stop=stop, on_progress=callback)
    assert not list(tmp_path.iterdir())


def test_existing_frames_are_never_overwritten(tmp_path):
    result = _run(tmp_path)
    with pytest.raises(ConfigError, match="存在"):
        _run(tmp_path, board=Board(False))
    assert hash_file(tmp_path / result.frames[0]["mask"]) == result.frames[0]["mask_sha256"]


@pytest.mark.parametrize(
    "params",
    [
        {"max_evidence_bytes": -1},
        {"max_evidence_bytes": True},
        {"calibrated": "yes"},
        {"tracks": []},
        {"extra_key": 1},
    ],
)
def test_invalid_configuration(tmp_path, params):
    with pytest.raises(ConfigError):
        _run(tmp_path, config=params)


def test_incomplete_stream_never_counts_as_complete(tmp_path):
    reader = _reader(
        _sample(0),
        kind="stream",
        declared_frames=None,
        clock_estimated=True,
        stop_reason="duration_limit",
        duration_limited=True,
        gaps=2,
        gap_ms=350,
        time_base="arrival_monotonic",
    )
    progress = []
    result = _run(
        tmp_path, reader=reader, source_sha256=None, on_progress=lambda **s: progress.append(s)
    )
    assert progress == [{"processed_frames": 1, "processed_ms": 500, "progress_ratio": None}]
    assert not result.summary["coverage_complete"]
    assert result.summary["gap_ms"] == 350
    assert result.summary["gaps"] == 2
    assert result.summary["source_sha256"] is None


def test_candidate_can_be_rejected_by_rules_without_renaming_brand(tmp_path):
    result = _run(tmp_path, logo=Logo(), gallery=Gallery(replace(MATCH, score=0.75)))
    assert result.frames[0]["brand_status"] == "recognized"
    assert result.report["filtered"][0]["reasons"] == ["score"]
    assert result.report["brands"] == []


def test_non_positive_cosine_is_not_a_positive_score(tmp_path):
    result = _run(tmp_path, logo=Logo(), gallery=Gallery(replace(UNKNOWN, score=-0.25)))
    assert result.frames[0]["logos"][0]["match"]["score"] == -0.25
    assert result.observations[0]["candidates"][0]["score"] == 0.0
    assert result.report["brands"] == []


def test_frame_callback_stops_at_last_complete_frame(tmp_path):
    reader = _reader(_sample(0), _sample(1), sampled_frames=1, stop_reason="running")
    calls = []

    def stop_after_first(row):
        calls.append(row["frame_index"])
        row["logos"].clear()
        return False

    result = _run(
        tmp_path, reader=reader, logo=Logo(), gallery=Gallery(MATCH), on_frame=stop_after_first
    )
    assert calls == [0] and len(result.frames[0]["logos"]) == 1
    assert next(reader).frame_index == 5
    assert result.summary["media"]["stop_reason"] == "frame_limit"
    assert result.summary["coverage_complete"] is False
    assert result.report["observed_ms"] == 500
    assert not (tmp_path / "frames" / "000000005").exists()
    _roundtrip(result)


def test_frame_callback_failure_or_cancellation_removes_evidence(tmp_path):
    stop = Event()

    def fail(row):
        raise ConfigError("test")

    def cancel(row):
        stop.set()
        return False

    with pytest.raises(ConfigError):
        _run(tmp_path, on_frame=fail)
    with pytest.raises(AnalysisCancelled):
        _run(tmp_path, on_frame=cancel, stop=stop)
    with pytest.raises(AnalysisCancelled):
        _run(
            tmp_path, reader=_reader(_sample(0), stop_reason="stopped"), on_frame=lambda row: False
        )
    assert not list(tmp_path.iterdir())


def test_recorded_stream_can_be_explicitly_finished_but_not_a_file(tmp_path):
    seen = []
    stream = _reader(_sample(0), _sample(1), kind="stream", stop_reason="operator_stop")
    result = _run(tmp_path / "good", reader=stream, on_frame=seen.append)
    assert seen == result.frames
    assert result.summary["media"]["stop_reason"] == "operator_stop"
    assert result.summary["coverage_complete"] is False
    assert result.report["observed_ms"] == 1000
    with pytest.raises(ConfigError):
        _run(tmp_path / "file", reader=_reader(_sample(0), stop_reason="operator_stop"))
    with pytest.raises(ConfigError):
        _run(tmp_path / "empty", reader=_reader(kind="stream", stop_reason="operator_stop"))


def test_scoreboard_before_models_preserves_evidence(tmp_path):
    sample = _sample(0)
    sample.image.paste("black", (0, 0, 96, 10))
    sample.image.paste("red", (24, 0, 48, 10))
    sample.image.paste("white", (72, 0, 96, 10))

    class CheckBoard(Board):
        def predict(self, image, size):
            assert image.getpixel((30, 5)) == (128, 128, 128)
            return super().predict(image, size)

    layout = dict(
        columns=[0, 0.25, 0.5, 0.75, 1], top=0, bottom=0.25, contrast=0.3, before_inference=True
    )
    result = _run(
        tmp_path,
        reader=_reader(sample),
        board=CheckBoard(),
        logo=Logo(),
        config=AnalysisConfig(board_logos={"scoreboard": layout}),
    )
    assert result.frames[0]["masked_scoreboard"] == [0, 0, 96, 10]
    assert result.frames[0]["board_pixels"] == 88 * 22
    assert sample.image.getpixel((30, 5)) == (255, 0, 0)


def test_temporal_pipeline_unconfirmed(tmp_path):
    from pitchside_ads.football.analysis import load_temporal

    class Review(Gallery):
        def evidence(self):
            return {
                "references": 3,
                "brands": 2,
                "suggestion": {"min_score": 0.65, "min_margin": 0.02, "chroma_floor": 0.04},
            }

        def match(self, crops, *, descriptors):
            self.calls += 1
            descriptors.append(("B", np.array([1.0, 0.0]), (0, 0, 0), (0, 0, 0)))
            if self.calls == 1:
                return [replace(UNKNOWN, best_id=None, second_id=None, withheld="low_margin")]
            return [replace(UNKNOWN, margin=0.1)]

    params = load_temporal("configs/football/temporal-hints.json")
    result = _run(
        tmp_path,
        reader=_reader(_sample(0), _sample(1)),
        gallery=Review(),
        logo=Logo(),
        config=AnalysisConfig(temporal=params),
    )
    m = result.frames[0]["logos"][0]["match"]
    assert m["temporal"]["source_id"] == result.frames[1]["logos"][0]["id"]
    assert m["best_id"] is None and m["brand_id"] is None and m["withheld"] == "low_margin"
    assert result.summary["temporal"] == params

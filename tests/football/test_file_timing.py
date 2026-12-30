"""Frame-level clock comparisons must not promote review hints to verified exposure."""

from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football import file_timing


@pytest.fixture
def recording():
    media = dict(
        stop_reason="eof",
        clock_estimated=False,
        time_base="pts",
        duration_limited=False,
        declared_mismatch=False,
        decoded_frames=6,
        sampled_frames=3,
        first_ms=700,
        last_ms=1845,
        sample_fps=10,
    )
    frames = [
        dict(
            frame_index=index,
            start_ms=start,
            end_ms=end,
            source_ms=start,
            gap_before_ms=gap,
            end_estimated=bool(i == 2),
        )
        for i, (index, start, end, gap) in enumerate(
            [(0, 700, 800, 0), (3, 1700, 1810, 900), (4, 1810, 1880, 0)]
        )
    ]
    report = dict(
        observed_ms=280,
        board_visible_ms=240,
        empty_board_ms=10,
        known_ms=0,
        unknown_ms=230,
    )
    rows = [
        SimpleNamespace(unavailable=reason)
        for reason in (None, "incomplete_search", "estimated_end")
    ]
    return dict(frames=frames, report=report, summary=dict(media=media)), rows


def test_source_offsets_and_gaps(tmp_path, monkeypatch, recording):
    facts, _ = recording
    video = tmp_path / "video.mp4"
    video.write_bytes(b"test")
    facts["summary"]["source_sha256"] = hash_file(video)
    monkeypatch.setattr(file_timing, "_load_sample", lambda item: recording)
    monkeypatch.setattr(
        file_timing,
        "_probe",
        lambda path, relative_clock: ([700, 740, 800, 1700, 1810, 1845], "1/1000", 0),
    )
    args = dict(
        video=video, bundle=tmp_path, manifest_sha256="0" * 64, video_id="example", max_gap_ms=500
    )
    result = file_timing.audit_recording(**args)
    assert result["gaps"] == [{"start_ms": 800, "end_ms": 1700}]
    assert result["gap_ms"] + result["report"]["observed_ms"] == 1180
    assert result["eligible_before_annotation_ms"] == 100
    assert result["estimated_tail_ms"] == 35
    assert result["excluded_observation_ms"] == {"incomplete_search": 110, "estimated_end": 70}
    assert not result["full_match_verified"] and not result["exposure_accuracy_verified"]
    video.write_bytes(b"different")
    with pytest.raises(ConfigError, match="来源"):
        file_timing.audit_recording(**args)


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("media", "stop_reason", "duration_limit"),
        ("media", "decoded_frames", 7),
        ("media", "declared_mismatch", True),
        ("report", "observed_ms", 281),
        ("frame", "source_ms", 1701),
        ("frame", "end_estimated", True),
        ("frame", "frame_index", 4),
        ("frame", "gap_before_ms", 899),
    ],
)
def test_reject_inconsistent_records(recording, target, field, value):
    facts, rows = recording
    objects = dict(
        media=facts["summary"]["media"], report=facts["report"], frame=facts["frames"][1]
    )
    objects[target][field] = value
    with pytest.raises(ConfigError):
        file_timing._reconcile(facts, rows, [700, 740, 800, 1700, 1810, 1845], 500)


@pytest.mark.parametrize("tick", [700, 699, 970])
def test_reject_bad_pts_or_unreported_coverage(recording, tick):
    with pytest.raises(ConfigError):
        file_timing._reconcile(*recording, [700, tick, 800, 1700, 1810, 1845], 500)


def test_gap_threshold_cannot_hide_missing_span(recording):
    with pytest.raises(ConfigError, match="断档"):
        file_timing._reconcile(*recording, [700, 740, 800, 1700, 1810, 1845], 900)


def test_exact_ticks():
    assert file_timing._decode_pts(
        b"pts=16000\npts=16528\ntime_base=1/16000\n", relative_clock=False
    ) == (
        [1000, 1033],
        "1/16000",
        0,
    )
    for output in (b"pts=N/A", b"pts=1", b"time_base=1/0", b"pts=1\ntime_base=0/1"):
        with pytest.raises(ConfigError):
            file_timing._decode_pts(output, relative_clock=False)


def test_opencv_origin_requires_stream_confirmation():
    output = b"pts=7\npts=40\ntime_base=1/1000\nstart_pts=7\n"
    assert file_timing._decode_pts(output, relative_clock=True) == ([0, 33], "1/1000", 7)
    assert file_timing._decode_pts(output, relative_clock=False) == ([7, 40], "1/1000", 0)
    with pytest.raises(ConfigError, match="流起点"):
        file_timing._decode_pts(output.replace(b"start_pts=7", b"start_pts=5"), relative_clock=True)

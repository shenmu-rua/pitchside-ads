"""纯合成录像和替身。不读取任务数据，不发起网络连接。"""

import importlib.util
from dataclasses import asdict
from itertools import pairwise
from threading import Event
from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football import media
from pitchside_ads.football.media import open_media, stream_source
from pitchside_ads.football.registry import STAGES
from pitchside_ads.infer.frames import FrameSourceError


def test_registration_without_opencv(monkeypatch):
    assert STAGES.template("media-sampler")["stream_clock"] == "pts"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert set(STAGES.missing("media-sampler")) == {"cv2", "numpy"}


@pytest.fixture
def path(tmp_path):
    source = tmp_path / "match.avi"
    source.write_bytes(b"RIFF\x20\0\0\0AVI " + bytes(28))
    return source


@pytest.fixture
def fake(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    state = SimpleNamespace(
        opened=[], released=0, sessions=[], fps=25, count=0, reads=0, times=None, stop=None, cv2=cv2
    )

    class Capture:
        def __init__(self, source, backend, *args):
            state.opened.append((source, backend, *args))
            self.session = state.sessions.pop(0)
            self.pos = 0
            self.pts = None
            if self.session == "error":
                raise RuntimeError(f"raw backend {source}")

        def isOpened(self):
            return self.session is not None

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return state.fps
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return state.count
            assert prop == cv2.CAP_PROP_POS_MSEC
            return self.pts

        def read(self):
            state.reads += 1
            if state.stop and state.reads == state.stop[0]:
                state.stop[1].set()
            if self.pos == len(self.session):
                return False, None
            item = self.session[self.pos]
            self.pos += 1
            color = (10, 20, 50)
            if isinstance(item, tuple):
                item, color = item
            self.pts = item
            return True, np.full((18, 32, 3), color, np.uint8)

        def release(self):
            state.released += 1

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    return state


def stream():
    return stream_source("field", {"field": "rtsp://camera.invalid/live"})


@pytest.mark.parametrize(
    "params",
    [
        {"sample_fps": 0},
        {"sample_fps": float("nan")},
        {"max_gap_ms": 0},
        {"cut_threshold": 1.01},
        {"max_duration_ms": -1},
        {"timeout_ms": 0},
        {"max_retries": -1},
        {"retry_ms": -1},
        {"stream_clock": "auto"},
        {"stream_clock": "arrival"},
    ],
)
def test_bad_options(path, params):
    with pytest.raises(ConfigError), open_media(path, **params):
        pytest.fail("错误参数不应打开视频")


@pytest.mark.parametrize("declared,actual", [(546, 543), (1154, 1151), (2, 8)])
def test_frame_count_is_only_advisory(path, fake, declared, actual):
    fake.sessions = [range(0, actual * 40, 40)]
    fake.count = declared
    with open_media(path) as reader:
        samples = list(reader)
    assert [s.frame_index for s in samples] == list(range(0, actual, 5))
    assert samples[0].image.mode == "RGB" and samples[0].image.getpixel((1, 1)) == (50, 20, 10)
    assert samples[-1].end_ms == actual * 40 and samples[-1].end_estimated
    assert not any(s.end_estimated for s in samples[:-1])
    stats = reader.stats
    assert stats.declared_frames == declared and stats.decoded_frames == actual
    assert stats.declared_mismatch and stats.stop_reason == "eof"
    assert stats.sampled_frames == len(samples)
    assert (stats.width, stats.height, stats.nominal_fps) == (32, 18, 25)
    assert fake.released == 1 and fake.reads == actual + 1


def test_vfr_grid_keeps_source_offset_without_sampling_drift(path, fake):
    fake.sessions = [[100, 137, 235, 380, 497, 510, 611, 707]]
    fake.fps = 120
    with open_media(path) as reader:
        rows = list(reader)
    assert [(s.frame_index, s.start_ms, s.end_ms) for s in rows] == [
        (0, 100, 380),
        (3, 380, 510),
        (5, 510, 707),
        (7, 707, 805),
    ]
    assert all(s.source_ms == s.start_ms for s in rows)
    assert reader.stats.time_base == "opencv_pos_msec" and not reader.stats.clock_estimated


def test_cut_between_grid_points_and_gap_are_not_joined(path, fake):
    white = (255, 255, 255)
    fake.sessions = [[0, 40, (80, white), (120, white), (960, white), (1000, white)]]
    with open_media(path) as reader:
        rows = list(reader)
    assert [(s.start_ms, s.end_ms, s.cut_id, s.gap_before_ms) for s in rows] == [
        (0, 80, 0, 0),
        (80, 120, 1, 0),
        (960, 1040, 2, 840),
    ]
    assert (reader.stats.cuts, reader.stats.gaps, reader.stats.gap_ms) == (1, 1, 840)


def test_disjoint_single_frame_has_no_unobserved_duration(path, fake):
    fake.sessions = [[10, 1500, 1540]]
    with open_media(path) as reader:
        (sample,) = reader
    assert sample.start_ms == 1500 and sample.gap_before_ms == 1490
    assert reader.stats.dropped_tails == 1


@pytest.mark.parametrize("timestamps", [[100, 100], [100, 95], [0, float("nan")], [-1], [None], []])
def test_invalid_time_or_empty_video_does_not_fall_back_to_fps(path, fake, timestamps):
    fake.sessions = [timestamps]
    with pytest.raises(FrameSourceError), open_media(path) as reader:
        list(reader)
    assert reader.stats.stop_reason == "error" and fake.released == 1


def test_single_frame_estimate_is_explicit(path, fake):
    fake.sessions = [[75], [75]]
    with open_media(path) as reader:
        (item,) = reader
    assert item.end_ms == 115 and item.end_estimated
    fake.fps = 0
    with pytest.raises(FrameSourceError, match="帧间隔"), open_media(path) as reader:
        list(reader)


@pytest.mark.parametrize("end,expected", [(205, 205), (760, 240)])
def test_duration_limit_includes_no_unknown_gap(path, fake, end, expected):
    fake.sessions = [[100, 140, 180, 260, 340, 1380, 1420]]
    with open_media(path, max_duration_ms=end) as reader:
        rows = list(reader)
    assert rows[-1].end_ms == 100 + expected
    assert reader.stats.stop_reason == "duration_limit" and reader.stats.duration_limited
    assert fake.reads < 7 and fake.released == 1
    assert reader.stats.gap_ms == end - expected


def test_stop_before_start_during_decode_and_consumer_break(path, fake):
    stop = Event()
    stop.set()
    with open_media(path, stop=stop) as reader:
        assert list(reader) == []
    assert reader.stats.stop_reason == "stopped" and not fake.opened
    stop.clear()
    fake.sessions = [[0, 40, 80, 120], [0, 120, 240, 360]]
    fake.stop = (3, stop)
    with open_media(path, stop=stop) as reader:
        (sample,) = reader
    assert sample.end_ms == 40 and not sample.end_estimated
    assert reader.stats.stop_reason == "stopped"
    with open_media(path) as reader:
        assert next(iter(reader)).end_ms == 240
    assert fake.released == 2 and reader.stats.stop_reason == "closed"


@pytest.mark.parametrize(
    "url",
    [
        "file:///private",
        "ftp://bad",
        "https://person:secret@host/live",
        "https://host/live?token=secret",
        "rtsp://host/live#key",
        "rtsp://host:bad/live",
        "http://[bad/",
        "http://host/\r\nsecret",
        "https://host/live%3ftoken=secret",
    ],
)
def test_presets_reject_invalid_or_sensitive_sources(url):
    with pytest.raises(ConfigError) as exc:
        stream_source("field", {"field": url})
    assert url not in str(exc.value) and "secret" not in str(exc.value)
    with pytest.raises(ConfigError):
        stream_source(url, {"field": "https://broadcast.invalid/live"})
    with pytest.raises(ConfigError), open_media(url):
        pytest.fail("不能直接打开 URL")


def test_external_files_rejected_before_decoder(path, fake):
    def atom(kind, data):
        return (len(data) + 8).to_bytes(4, "big") + kind + data

    external = atom(b"url ", bytes(4) + b"https://outside.invalid/video")
    dref = atom(b"dref", bytes(7) + b"\x01" + external)
    video = atom(b"ftyp", b"isom" + bytes(12)) + atom(b"moov", atom(b"trak", atom(b"dinf", dref)))
    for unsafe in [
        video.replace(b"url " + bytes(4), b"url " + bytes(3) + b"\x01"),
        b"#EXTM3U\nhttps://outside.invalid/segment.ts",
        b"ffconcat version 1.0",
        video,
    ]:
        path.write_bytes(unsafe)
        with pytest.raises(FrameSourceError), open_media(path) as reader:
            list(reader)
    assert not fake.opened


def test_reconnect_preserves_discontinuity_and_timeouts(fake, monkeypatch):
    fake.sessions = [[1300, 1340], [0, 40]]
    ticks = iter([0, 40, 300, 340])
    monkeypatch.setattr(
        media, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks) * 1_000_000)
    )
    with open_media(stream(), timeout_ms=3500, retry_ms=0, max_retries=1) as reader:
        rows = list(reader)
    assert [
        (r.frame_index, r.source_ms, r.start_ms, r.end_ms, r.cut_id, r.gap_before_ms) for r in rows
    ] == [(0, 1300, 0, 40, 0, 0), (2, 0, 300, 340, 1, 260)]
    assert all(not r.end_estimated for r in rows)
    stats = reader.stats
    assert (stats.disconnects, stats.retries, stats.reconnects) == (2, 1, 1)
    assert stats.gaps == 1 and stats.gap_ms == 260 and stats.stop_reason == "disconnected"
    assert "camera.invalid" not in repr(asdict(stats)) + repr(rows) + repr(stream())
    assert fake.released == 2 and len(fake.opened) == 2
    for _, backend, args in fake.opened:
        assert backend == fake.cv2.CAP_FFMPEG
        assert args == [
            fake.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            3500,
            fake.cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            3500,
        ]


def test_stream_errors_are_sanitized_and_retries_bounded(fake, caplog):
    fake.sessions = ["error", None, "error"]
    with pytest.raises(FrameSourceError) as exc, open_media(stream(), retry_ms=0) as reader:
        list(reader)
    assert "camera.invalid" not in str(exc.value) + caplog.text
    assert len(fake.opened) == 3 and reader.stats.retries == 2
    assert reader.stats.stop_reason == "error" and fake.released == 1


def test_stop_during_retry(fake):
    class Stop(Event):
        def wait(self, timeout=None):
            assert timeout == 30
            self.set()
            return True

    fake.sessions = [None]
    with open_media(stream(), stop=Stop(), retry_ms=30000) as reader:
        assert list(reader) == []
    assert reader.stats.stop_reason == "stopped" and len(fake.opened) == 1


def test_arrival_clock_is_explicit_no_automatic_fallback(fake, monkeypatch):
    fake.sessions = [[0, 0], [0, 0, 0, 0]]
    with pytest.raises(FrameSourceError), open_media(stream()) as reader:
        list(reader)
    ticks = iter([700, 700, 900, 960])
    monkeypatch.setattr(
        media, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks) * 1_000_000)
    )
    with open_media(stream(), stream_clock="arrival", max_retries=0) as reader:
        rows = list(reader)
    assert [(r.start_ms, r.end_ms, r.source_ms) for r in rows] == [(0, 200, None), (200, 260, None)]
    assert reader.stats.time_base == "arrival_monotonic" and reader.stats.clock_estimated
    assert reader.stats.coalesced_frames == 1


@pytest.mark.parametrize("ext,codec", [("avi", "MJPG"), ("mp4", "mp4v"), ("webm", "VP80")])
def test_local_synthetic_video(tmp_path, ext, codec):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = tmp_path / f"synthetic.{ext}"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10, (64, 36))
    if not out.isOpened():
        pytest.skip(f"当前 OpenCV 没有 {codec} 编码器")
    try:
        for _ in range(11):
            out.write(np.full((36, 64, 3), (10, 20, 180), np.uint8))
    finally:
        out.release()
    with open_media(path, sample_fps=5.0) as reader:
        rows = list(reader)
    assert [r.start_ms for r in rows] == [0, 200, 400, 600, 800, 1000]
    assert rows[-1].end_ms == 1100 and rows[-1].end_estimated
    assert rows[0].image.getpixel((0, 0)) == pytest.approx((180, 20, 10), abs=6)
    assert reader.stats.decoded_frames == 11


def test_missing_timeout_support_rejected_before_network(fake, monkeypatch):
    monkeypatch.delattr(fake.cv2, "CAP_PROP_READ_TIMEOUT_MSEC")
    with pytest.raises(FrameSourceError, match="超时"), open_media(stream()) as reader:
        list(reader)
    assert not fake.opened and reader.stats.stop_reason == "error"


def test_random_vfr_never_bridges_discontinuity(path, fake):
    import random

    rng = random.Random(73)
    times = [175]
    for _ in range(180):
        times.append(times[-1] + rng.choice([20, 33, 40, 70, 76, 126, 920]))
    gaps = [(a, b) for a, b in pairwise(times) if b - a > 500]
    fake.sessions = [times]
    with open_media(path, sample_fps=7.5) as reader:
        rows = list(reader)
    assert reader.stats.gaps == len(gaps)
    assert reader.stats.gap_ms == sum(b - a for a, b in gaps)
    for sample in rows:
        assert sample.start_ms == times[sample.frame_index] < sample.end_ms
        assert not any(sample.start_ms < b and a < sample.end_ms for a, b in gaps)
    assert all(a.end_ms <= b.start_ms for a, b in pairwise(rows))


def test_early_file_end_cannot_overrun_explicit_limit(path, fake):
    fake.sessions = [[10, 50]]
    with open_media(path, max_duration_ms=60) as reader:
        row = next(reader)
        assert not list(reader)
    assert row.end_ms == 70 and row.end_estimated
    assert reader.stats.stop_reason == "duration_limit"

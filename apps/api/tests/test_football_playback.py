"""回放测试只用本机合成 AVI 或解码替身。不加载真实权重和直播源。"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football import playback as replay
from pitchside_api import football_playback as service_module
from pitchside_api.errors import ApiError
from pitchside_api.football_jobs import FootballJobs
from pitchside_api.football_playback import FootballPlayback
from pitchside_api.football_store import StoreNotFound

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


class _Board:
    task = "segment"

    def predict(self, image, size):
        return np.zeros((image.height, image.width), dtype=bool)


class _Models:
    def snapshot(self, *, board, logo, brand, device):
        assert device == "cpu" and logo is None and brand is None
        return {"board": {"id": board}, "logo": None, "brand": {"enabled": False}, "device": device}

    def load(self, snapshot):
        return SimpleNamespace(board=_Board(), logo=None, brand=None, verify=lambda: None)


def test_unsampled_and_missing_originals_are_reference_only(tmp_path):
    path = tmp_path / "v.avi"
    codec = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), codec, 20, (128, 64))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 未内置 MJPEG 编码器")
    try:
        for i in range(100):
            writer.write(np.full((64, 128, 3), i * 2, dtype=np.uint8))
    finally:
        writer.release()
    jobs = FootballJobs(tmp_path / "f", models=_Models(), streams={}, max_evidence_bytes=0)
    playback = FootballPlayback(jobs)
    try:
        with path.open("rb") as f:
            job = jobs.submit_file(f, filename="match.avi", board="test")["id"]
        with jobs._changed:
            assert jobs._changed.wait_for(
                lambda: not jobs._queue and jobs._active is None, timeout=25
            )
        original = jobs.get(job, detail=True)
        assert original["status"] == "finished" and original["processed_frames"] == 10
        assert original["export_status"] == "ready"
        assert all(f["original"] is None for f in jobs.frames(job)["items"])
        with pytest.raises(StoreNotFound):
            jobs.evidence(job, 40, "original")
        preview = playback.frame(job, frame_index=43, max_width=64)
        info = preview.metadata()
        assert info["archival"] is False and info["kind"] == "source_replay"
        assert info["exact"] and info["source_ms"] == 2150 and info["frame_index"] == 43
        assert info["method"] == "sample_anchor" and info["source_sha256"] == hash_file(path)
        assert info["jpeg_sha256"] == hashlib.sha256(preview.jpeg).hexdigest()
        assert "jpeg" not in info and str(tmp_path) not in json.dumps(info)
        with Image.open(BytesIO(preview.jpeg)) as image:
            assert image.size == (64, 32) and image.format == "JPEG"
            assert abs(image.getpixel((2, 2))[0] - 86) <= 3
        timed = playback.frame(job, time_ms=2179)
        assert timed.frame_index == 43 and timed.source_ms == 2150 and not timed.exact
        assert timed.index_exact and not timed.time_exact
        still = playback.frame(job, time_ms=2000)
        assert still.exact and still.frame_index == 40
        assert jobs.get(job, detail=True) == original
        assert not list((jobs.source(job).parent / "frames").iterdir())
    finally:
        playback.close()
        jobs.close()


class _Jobs:
    def __init__(self, tmp_path):
        self.path = tmp_path / "source.avi"
        self.path.write_bytes(b"RIFF\x00\x00\x00\x00AVI " + b"x" * 50)
        self.row = {
            "status": "finished",
            "source_kind": "file",
            "summary": {"source_sha256": hash_file(self.path), "frames_sha256": "a" * 64},
        }
        self.store = SimpleNamespace(get=lambda job_id: self.row)
        self.count = 0
        self.rows = []

    def _frames(self, row):
        return self.rows

    def source(self, job_id):
        self.count += 1
        return self.path


class _Capture:
    def __init__(self, values):
        self.values = values
        self.current = -1
        self.opened = True
        self.reads = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 128,
            cv2.CAP_PROP_FRAME_HEIGHT: 64,
            cv2.CAP_PROP_POS_FRAMES: self.current + 1,
            cv2.CAP_PROP_POS_MSEC: self.values[self.current],
        }[prop]

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.current = value - 1
        else:
            self.current = (
                next((i for i, v in enumerate(self.values) if v >= value), len(self.values)) - 1
            )
        return True

    def read(self):
        self.reads += 1
        self.current += 1
        if self.current >= len(self.values):
            return False, None
        return True, np.full((64, 128, 3), self.current % 255, dtype=np.uint8)

    def release(self):
        self.opened = False


@pytest.fixture
def sample(tmp_path, monkeypatch):
    jobs = _Jobs(tmp_path)
    captures = []

    def open_video(cv, path):
        assert path == jobs.path
        cap = _Capture([i * 40 for i in range(100)])
        captures.append(cap)
        return cap

    monkeypatch.setattr(replay, "_open", open_video)
    service = FootballPlayback(jobs)
    try:
        yield service, jobs, captures
    finally:
        service.close()


def test_random_seek_estimate_and_verified_anchor(sample):
    svc, jobs, caps = sample
    result = svc.frame("a", frame_index=90)
    assert result.frame_index == 90 and result.source_ms == 3600
    assert not result.exact and result.method == "seek"
    assert not caps[0].opened and caps[0].reads == 3
    assert svc.frame("a", frame_index=90) is result
    assert len(caps) == 1 and jobs.count == 1
    jobs.rows = [{"frame_index": 80, "source_ms": 3200}]
    other = svc.frame("b", frame_index=90)
    assert other.exact and other.method == "sample_anchor"
    assert len(caps) == 2 and jobs.count == 2
    assert svc.frame("b", time_ms=3600).exact


def test_vfr_floor_and_discontinuity_are_visible(sample, monkeypatch):
    svc, _, _ = sample
    monkeypatch.setattr(replay, "_open", lambda *_: _Capture([0, 38, 102, 140, 570]))
    assert svc.frame("s", time_ms=102).frame_index == 2
    gap = svc.frame("s", time_ms=166)
    assert gap.frame_index == 3 and gap.source_ms == 140 and not gap.exact
    assert gap.limitations and gap.requested_time_ms == 166
    with pytest.raises(ApiError) as error:
        svc.frame("s", time_ms=600)
    assert error.value.status == 416


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"frame_index": 2, "time_ms": 100},
        {"frame_index": -1},
        {"time_ms": True},
        {"frame_index": 2.0},
        {"time_ms": 2**40},
        {"time_ms": 2, "max_width": 4096},
        {"time_ms": 0, "max_width": True},
    ],
)
def test_invalid_queries_do_not_touch_media(sample, inputs):
    svc, jobs, caps = sample
    with pytest.raises(ApiError) as error:
        svc.frame("s", **inputs)
    assert error.value.status == 400 and not caps and jobs.count == 0


@pytest.mark.parametrize(
    ("kind", "status"),
    [("stream", "finished"), ("image", "finished"), ("file", "running"), ("file", "cancelled")],
)
def test_replay_requires_a_finished_recording(sample, kind, status):
    svc, jobs, caps = sample
    jobs.row.update(source_kind=kind, status=status)
    with pytest.raises(ApiError):
        svc.frame("s", frame_index=0)
    assert not caps and jobs.count == 0


def test_reject_changed_source_despite_same_size_and_mtime(sample):
    svc, jobs, caps = sample
    svc.frame("s", frame_index=0)
    before = jobs.path.stat()
    jobs.path.write_bytes(jobs.path.read_bytes()[:-1] + b"y")
    os.utime(jobs.path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ApiError):
        svc.frame("s", frame_index=0)
    assert len(caps) == 1 and not svc._cache
    with pytest.raises(ApiError):
        svc.frame("s", frame_index=1)
    assert len(caps) == 1


def test_file_changed_during_decode_fails_closed(sample, monkeypatch):
    svc, jobs, caps = sample
    original = replay._jpeg

    def encode(*args):
        jobs.path.write_bytes(b"modified")
        return original(*args)

    monkeypatch.setattr(replay, "_jpeg", encode)
    with pytest.raises(ApiError):
        svc.frame("s", frame_index=1)
    assert not caps[0].opened and not svc._cache


def test_fails_if_anchored_timestamp_and_frame_do_not_match(sample):
    svc, jobs, _ = sample
    jobs.rows = [{"frame_index": 80, "source_ms": 3240}]
    with pytest.raises(ApiError, match="不一致"):
        svc.frame("s", frame_index=90)


def test_capture_exception_is_redacted_and_handle_closed(sample, monkeypatch, caplog):
    svc, _jobs, _ = sample
    cap = _Capture([0])

    def fail():
        raise RuntimeError("rtsp://private@example.invalid/live?token=private")

    cap.read = fail
    monkeypatch.setattr(replay, "_open", lambda *_: cap)
    with pytest.raises(ApiError) as error:
        svc.frame("s", frame_index=0)
    assert "private" not in str(error.value) and "private" not in caplog.text
    assert error.value.__suppress_context__ and not cap.opened


def test_limits_steps_and_jpeg_size(sample, monkeypatch):
    svc, _jobs, caps = sample
    with monkeypatch.context() as local:
        local.setattr(replay, "_MAX_STEPS", 2)
        with pytest.raises(ApiError, match="定位上限"):
            svc.frame("s", frame_index=5)
        assert caps[-1].reads == 2 and not caps[-1].opened
    with monkeypatch.context() as local:
        local.setattr(replay, "_MAX_JPEG", 20)
        with pytest.raises(ApiError) as error:
            svc.frame("s", frame_index=1)
        assert error.value.status == 413 and not caps[-1].opened
    for i in range(11):
        svc.frame("s", frame_index=i)
    assert len(svc._cache) == service_module._CACHE


def test_concurrent_scrub_is_rejected_without_queue(sample, monkeypatch):
    svc, _, _ = sample
    entered, release = Event(), Event()
    original = replay._open

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(replay, "_open", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(svc.frame, "s", frame_index=1)
        try:
            assert entered.wait(5)
            with pytest.raises(ApiError) as error:
                svc.frame("s", frame_index=2)
            assert error.value.status == 429
        finally:
            release.set()
        assert first.result().frame_index == 1
    svc.close()
    with pytest.raises(ApiError) as error:
        svc.frame("s", frame_index=1)
    assert error.value.status == 503


def test_invalid_timestamps_are_not_synthesized(sample, monkeypatch):
    svc, _, _ = sample
    monkeypatch.setattr(replay, "_open", lambda *_: _Capture([float("nan"), float("nan")]))
    frame = svc.frame("s", frame_index=1)
    assert frame.source_ms is None and frame.index_exact and not frame.time_exact
    with pytest.raises(ApiError, match="源时间戳"):
        svc.frame("s", time_ms=1)
    monkeypatch.setattr(replay, "_open", lambda *_: _Capture([0, 0]))
    with pytest.raises(ApiError, match="重复"):
        svc.frame("s", time_ms=1)

"""Synthetic HTTP only. No caller-supplied endpoint, real models or existing job files."""

import importlib.util
import json
import os
import subprocess
import sys
import threading
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest

from pitchside_ads.common import paths
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import is_run_id

cv2 = pytest.importorskip("cv2")
pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def probe():
    path = Path(__file__).parents[3] / "scripts" / "football_stream_timing.py"
    spec = importlib.util.spec_from_file_location("stream_timing_probe", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name)


def _workspace(patch, root):
    paths.init_workspace(root)
    patch.chdir(root)
    patch.setenv(paths.ENV_HOME, str(root))
    paths.clear_cache()


@pytest.fixture(scope="module")
def measured(probe, tmp_path_factory):
    if not any(
        "FFMPEG:" in line and "YES" in line for line in cv2.getBuildInformation().splitlines()
    ):
        pytest.skip("本机 OpenCV 未提供 FFmpeg")
    root = tmp_path_factory.mktemp("stream-timing")
    with pytest.MonkeyPatch.context() as patch:
        _workspace(patch, root)
        try:
            payload = probe.run_probe(repeats=1)
            target = paths.run_dir("stream-timing", payload["run_id"])
            assert is_run_id(payload["run_id"]) and list(target.iterdir()) == [
                target / "probe.json"
            ]
            raw = (target / "probe.json").read_text(encoding="utf-8")
            assert json.loads(raw) == payload and not list(root.glob("stream-check-*"))
            assert not any(s in raw for s in (str(root), "127.0.0.1", "http://", "credential"))
            assert not any(root.rglob("*.avi")) and not any(root.rglob("*.sqlite3"))
        finally:
            paths.clear_cache()
    assert payload["schema"] == "football-stream-timing-v1" and payload["synthetic"] is True
    assert payload["profile"]["script_sha256"] == hash_file(Path(probe.__file__))
    assert payload["profile"]["source_fps"] == 20 and payload["profile"]["sample_fps"] == [
        2,
        5,
        10,
        20,
    ]
    assert [
        x["sent_bytes"] < x["declared_bytes"] for x in payload["profile"]["reconnect_replies"]
    ] == [True, True, False]
    return payload


@pytest.mark.parametrize("mode", ["continuous", "reconnect"])
@pytest.mark.parametrize(
    "fps,tp,fp,fn,extra,missed",
    [
        (2, 2, 1, 9, 1000, 950),
        (5, 5, 4, 6, 1150, 900),
        (10, 10, 0, 1, 350, 200),
        (20, 11, 0, 0, 0, 0),
    ],
)
def test_sample_grid_versus_exact_source_events(measured, mode, fps, tp, fp, fn, extra, missed):
    (record,) = [r for r in measured["runs"] if r["case"] == mode and r["fps"] == fps]
    stats = record["metrics"]
    splits = 2 if mode == "reconnect" else 0
    assert stats["tp"] == tp + splits and stats["fp"] == fp and stats["fn"] == fn
    assert stats["recall"] == pytest.approx((tp + splits) / (11 + splits))
    assert stats["precision"] == pytest.approx((tp + splits) / (tp + fp + splits))
    assert stats["truth_ms"] == 3950 and stats["duration_error_ms"] == extra - missed
    assert stats["extra_ms"] == extra and stats["missed_ms"] == missed
    assert stats["predicted_ms"] == 3950 + extra - missed
    assert record["observed_ms"] == 6000 and not record["coverage_complete"]
    assert record["media"]["sampled_frames"] == 6 * fps
    assert record["media"]["decoded_frames"] == 121 + splits
    assert record["requests"] == splits + 1
    assert record["archive"]["verified"] and record["archive"]["files"] >= 6 * fps * 3
    timing = record["timing"]
    assert timing["total_ms"] == pytest.approx(timing["through_commit_ms"] + timing["export_ms"])
    assert timing["total_ms"] > timing["through_commit_ms"] > 0
    assert measured["summary"][mode][str(fps)]["metrics"] == stats


def test_same_color_at_both_edges_does_not_bridge_a_real_reconnect(measured):
    for record in measured["runs"]:
        media = record["media"]
        assert not media["clock_estimated"] and media["time_base"] == "opencv_pos_msec"
        if record["case"] == "continuous":
            assert media["stop_reason"] == "duration_limit" and not record["boundaries"]
            assert media["disconnects"] == media["reconnects"] == media["gap_ms"] == 0
            continue
        assert media["stop_reason"] == "disconnected" and media["disconnects"] == 3
        assert media["retries"] == media["reconnects"] == media["gaps"] == 2
        assert media["last_ms"] == 6000 + media["gap_ms"]
        assert (
            media["dropped_tails"] == 3
            and record["gap_observed_ms"] == record["gap_exposed_ms"] == 0
        )
        assert [b["first_frame_index"] for b in record["boundaries"]] == [41, 82]
        for boundary in record["boundaries"]:
            left, right = boundary["from_ms"], boundary["to_ms"]
            assert right - left == boundary["gap_ms"] > 0
            assert boundary["first_source_ms"] == 0 and boundary["new_track"] is True
            assert boundary["server_silence_ms"] > 0
            for spans in (record["truth"], record["predicted"]):
                assert any(b == left for _, b in spans) and any(a == right for a, _ in spans)
                assert all(b <= left or a >= right for a, b in spans)


def test_natural_eof_operator_stop_and_clipped_outage(measured):
    checks = measured["checks"]
    file, stop, clip = checks["file"], checks["stop"], checks["gap_limit"]
    assert file["media"]["stop_reason"] == "eof" and file["coverage_complete"]
    assert file["observed_ms"] == 6000 and file["media"]["last_ms"] == 5950
    assert file["predicted"] == file["truth"] and file["metrics"]["recall"] == 1
    assert stop["media"]["stop_reason"] == "operator_stop" and stop["media"]["disconnects"] == 0
    assert 0 < stop["observed_ms"] == stop["media"]["last_ms"] < 6000
    assert clip["media"]["last_ms"] > clip["limit_ms"] == 2200
    assert clip["media"]["reconnects"] == 1 and clip["media"]["gap_ms"] == 200
    assert clip["observed_ms"] == 2000 and all(b <= 2000 for _, b in clip["predicted"])
    assert all(c["archive"]["verified"] for c in (file, stop, clip))


def test_opening_and_reading_timeout_are_distinct(measured):
    opening = measured["checks"]["open"]
    reading = measured["checks"]["read"]
    assert opening["decoded_frames"] == 0 and opening["stop_reason"] == "error"
    assert reading["stop_reason"] == "disconnected" and reading["decoded_frames"] == 80
    assert reading["last_ms"] == 3950
    assert all(row["elapsed_ms"] >= row["timeout_ms"] * 0.9 for row in (opening, reading))


@pytest.mark.parametrize(
    "option",
    [
        ["--url", "http://127.0.0.1/private"],
        ["--password", "private"],
        ["--stream", "https://private.invalid"],
        ["--target", "../private"],
        ["--repeats", "private"],
        ["--repeats", "5"],
        ["--rep", "1"],
    ],
)
def test_cli_never_accepts_or_echoes_external_input(probe, option, capsys, monkeypatch):
    monkeypatch.setattr(probe, "run_probe", lambda **kw: pytest.fail("invalid request accepted"))
    with pytest.raises(SystemExit) as exc:
        probe.main(option)
    assert exc.value.code == 2 and "private" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "status,export_status,message",
    [
        ("failed", "none", "合成分析任务未完成"),
        ("finished", "failed", "报告自动导出失败"),
        ("finished", "preparing", "未收到报告发布确认"),
        ("finished", "ready", "核验包数量不为一"),
    ],
)
def test_archive_failure_distinguishes_stages_without_echoing_input(
    probe, status, export_status, message
):
    row = dict(status=status, export_status=export_status, exports=[], error="private")
    with pytest.raises(probe.ProbeError, match=message) as caught:
        probe._archive(None, row)
    assert "private" not in str(caught.value)


@pytest.mark.parametrize("count", [False, 0, 5, 1.5, "1"])
def test_no_unbounded_or_invalid_runs(probe, count):
    with pytest.raises(probe.ProbeError):
        probe.run_probe(repeats=count)


@pytest.mark.parametrize(
    "header,value",
    [
        ("Authorization", "private"),
        ("Proxy-Authorization", "private"),
        ("Cookie", "private"),
        ("Range", "bytes=100-"),
        ("Host", "private.invalid"),
        ("path", "/other"),
        ("path", "/synthetic.avi?private"),
    ],
)
def test_listener_does_not_serve_alternative_paths_or_auth(probe, header, value):
    handler = object.__new__(probe._Send)
    handler.server = SimpleNamespace(
        server_address=(probe.HOST, 12345), calls=[], plan=[None], failed=False
    )
    handler.client_address = (probe.HOST, 12346)
    handler.path = probe.ROUTE if header != "path" else value
    handler.headers = Message()
    handler.headers["Host"] = f"{probe.HOST}:12345"
    if header != "path":
        handler.headers[header] = value
    codes = []
    handler.send_error = codes.append
    handler.do_GET()
    assert codes == [400] and handler.server.failed and not handler.server.calls


def test_controller_timeout_drops_partial_output_without_touching_user_settings(
    probe, tmp_path, monkeypatch
):
    _workspace(monkeypatch, tmp_path)
    markers = [
        "HTTP_PROXY",
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "PITCHSIDE_FOOTBALL_STREAMS",
        "PITCHSIDE_FOOTBALL_ACCEPTANCE_ISSUER_TOKEN_SHA256",
    ]
    for key in markers:
        monkeypatch.setenv(key, "do-not-forward")

    def timeout(command, **kw):
        assert kw["timeout"] == 420 and kw["env"]["NO_PROXY"] == probe.HOST
        assert all(k not in kw["env"] for k in markers)
        scratch = kw["cwd"]
        assert scratch.parent == tmp_path and kw["env"]["PITCHSIDE_HOME"] == str(scratch)
        (scratch / "incomplete").write_bytes(b"partial")
        raise subprocess.TimeoutExpired(command, kw["timeout"])

    monkeypatch.setattr(probe.subprocess, "run", timeout)
    try:
        with pytest.raises(probe.ProbeError):
            probe.run_probe(repeats=1)
        assert not list(tmp_path.glob("stream-check-*")) and not list(tmp_path.rglob("probe.json"))
        assert all(os.environ[k] == "do-not-forward" for k in markers)
    finally:
        paths.clear_cache()


def test_listener_is_closed_even_if_checks_raise(probe):
    previous = set(threading.enumerate())
    with pytest.raises(probe.ProbeError, match="fixture"), probe._feed([]) as (server, aliases):
        assert server.server_address[0] == "127.0.0.1" and set(aliases) == {probe.ALIAS}
        raise probe.ProbeError("fixture")
    assert server.socket.fileno() == -1
    assert not any(t.name == "synthetic-stream" for t in set(threading.enumerate()) - previous)

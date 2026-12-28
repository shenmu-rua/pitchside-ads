"""纯本机双路直播队列验收。两条临时 MJPEG AVI，经回环送到正式解码器。"""

import importlib.util
import json
import threading
from pathlib import Path

import pytest

from pitchside_ads.common.fingerprint import hash_file

cv2 = pytest.importorskip("cv2")
pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def probe():
    path = Path(__file__).parents[3] / "scripts" / "football_multistream.py"
    spec = importlib.util.spec_from_file_location("multistream_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _owned_threads():
    return {
        t
        for t in threading.enumerate()
        if t.name in ("football-analysis", "synthetic-video", "dual-memory")
    }


@pytest.fixture(scope="module")
def measured(probe, tmp_path_factory):
    if not any("FFMPEG:" in r and "YES" in r for r in cv2.getBuildInformation().splitlines()):
        pytest.skip("当前 OpenCV 未编译 FFmpeg")
    root = tmp_path_factory.mktemp("dual")
    target = root / "out"
    before = _owned_threads()
    payload = probe.run_probe(target, include_isolated=True)
    assert _owned_threads() == before
    assert list(root.iterdir()) == [target]
    assert [p.name for p in target.iterdir()] == ["probe.json"]
    raw = (target / "probe.json").read_text(encoding="utf-8")
    assert str(root) not in raw and "127.0.0.1" not in raw and "http://" not in raw
    assert payload == json.loads(raw)
    assert payload["schema"] == "football-multistream-probe-v1" and payload["synthetic"]
    assert payload["model"] == "fixed_mask_cpu"
    assert payload["profile"]["script_sha256"] == hash_file(Path(probe.__file__))
    assert payload["profile"]["normal_order"] == [["shared", "isolated"]]
    assert payload["profile"]["input_sha256"]["red"] != payload["profile"]["input_sha256"]["blue"]
    assert set(payload["modes"]) == {"shared", "isolated"}
    return payload["modes"]


def test_default_single_worker_serializes_both_submissions(measured):
    normal = measured["shared"]["normal"][0]
    resources = normal["resources"]
    assert resources["workers"] == resources["peak_active"] == 1
    assert (
        resources["max_pending_per_queue"] == 4
        and resources["max_evidence_bytes_per_job"] == 512 * 1024**2
    )
    assert resources["overlap_ms"] == 0
    first, second = sorted(normal["streams"].values(), key=lambda s: s["finished_ms"])
    assert second["submit_ms"] + second["submit_to_analysis_ms"] >= first["finished_ms"] - 1e-6
    assert second["waiting_after_submit_ms"] >= 0


@pytest.mark.parametrize("mode", ["shared", "isolated"])
def test_two_source_clocks_and_evidence_are_independent(measured, mode):
    normal = measured[mode]["normal"][0]
    red, blue = normal["streams"]["red"], normal["streams"]["blue"]
    assert red["status"] == blue["status"] == "finished"
    assert red["observed_ms"] == blue["observed_ms"] == 1200
    assert red["source_ms"] == list(range(0, 1200, 100))
    assert blue["source_ms"] == list(range(0, 1200, 200))
    assert (red["observations"], blue["observations"]) == (12, 6)
    for name in (
        "job_id",
        "first_image_sha256",
        "first_mask_sha256",
        "archive_sha256",
        "manifest_sha256",
        "frame_sha256",
    ):
        assert red[name] != blue[name]
    for stream in (red, blue):
        assert stream["requests"] >= 1
        assert stream["media"]["stop_reason"] == "duration_limit"
        assert not stream["media"]["clock_estimated"]
        assert stream["evidence_bytes"] > 0 and stream["archive_bytes"] > 0


@pytest.mark.parametrize("mode", ["shared", "isolated"])
def test_statistics_only_include_normal_runs(measured, mode):
    report = measured[mode]
    assert len(report["normal"]) == 1
    stats = report["normal"][0]["resources"]
    assert stats["wall_s"] > 0 and stats["process_cpu_s"] >= 0
    assert stats["samples_per_second"] == pytest.approx(18 / stats["wall_s"])
    assert stats["mean_cpu_cores"] == pytest.approx(stats["process_cpu_s"] / stats["wall_s"])
    assert stats["persisted_bytes"] > stats["archive_bytes"] > 0
    assert stats["rss_sample_count"] >= 0
    if stats["rss_sample_count"]:
        assert stats["sampled_peak_rss_bytes"] > 0
    else:
        assert stats["sampled_peak_rss_bytes"] is None
    assert report["summary"]["samples_per_second"]["median"] == stats["samples_per_second"]
    for check in report["checks"].values():
        assert "samples_per_second" not in check["resources"]


@pytest.mark.parametrize("mode", ["shared", "isolated"])
def test_disconnect_keeps_only_confirmed_time_and_does_not_interrupt_peer(measured, mode):
    data = measured[mode]["checks"]["disconnect"]["streams"]
    partial, healthy = data["red"], data["blue"]
    assert partial["requests"] >= 3 and partial["media"]["retries"] == 2
    assert partial["media"]["disconnects"] == 1 and partial["media"]["reconnects"] == 0
    assert partial["media"]["stop_reason"] == "disconnected"
    assert partial["status"] == healthy["status"] == "finished"
    assert partial["observed_ms"] == 600
    assert partial["source_ms"] == [0, 100, 200, 300, 400, 500]
    assert healthy["media"]["stop_reason"] == "duration_limit"
    assert healthy["observed_ms"] == 1200 and healthy["archive_bytes"] > 0


@pytest.mark.parametrize("mode", ["shared", "isolated"])
def test_complete_source_failure_leaves_no_result_and_healthy_peer_finishes(measured, mode):
    streams = measured[mode]["checks"]["unavailable"]["streams"]
    assert streams["red"]["status"] == "failed" and streams["red"]["requests"] >= 3
    assert "archive_sha256" not in streams["red"]
    assert streams["blue"]["status"] == "finished" and streams["blue"]["archive_bytes"] > 0


def test_cancelling_queued_stream_makes_no_http_request(measured):
    case = measured["shared"]["checks"]["cancel_waiting"]
    cancelled = case["cancelled"]
    other = next(x for x in case["streams"] if x != cancelled)
    result = case["streams"][cancelled]
    assert result["status"] == "cancelled"
    assert result["requests"] == 0 and result["analysis_ms"] is None
    assert "archive_sha256" not in result
    assert case["streams"][other]["status"] == "finished"


@pytest.mark.parametrize("mode", ["shared", "isolated"])
def test_active_cancellation_and_independent_worker_completion(measured, mode):
    case = measured[mode]["checks"]["cancel_active"]
    red, blue = case["streams"]["red"], case["streams"]["blue"]
    assert case["cancelled"] == "red"
    assert red["requests"] >= 1 and red["status"] == "cancelled"
    assert "archive_sha256" not in red and blue["status"] == "finished"
    if mode == "isolated":
        assert case["resources"]["workers"] == case["resources"]["peak_active"] == 2
        assert case["resources"]["overlap_ms"] > 0
        assert blue["finished_ms"] < red["finished_ms"]
    else:
        assert case["resources"]["overlap_ms"] == 0


@pytest.mark.parametrize("count", [False, 0, 6, 1.5, "3"])
def test_rejects_unbounded_or_noninteger_work_without_publishing(probe, tmp_path, count):
    with pytest.raises(probe.ProbeError):
        probe.run_probe(tmp_path / "invalid", repeats=count)
    assert not list(tmp_path.iterdir())


def test_no_benchmark_on_existing_target_or_bad_cli_options(probe, tmp_path, capsys):
    marker = tmp_path / "keep"
    marker.write_text("unchanged", encoding="utf-8")
    assert probe.main(["--target", str(tmp_path)]) == 1
    assert "新" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        probe.main(["--target", str(tmp_path), "--repeats", "6"])
    assert exc.value.code == 2 and marker.read_text(encoding="utf-8") == "unchanged"


def test_command_only_opts_in_to_isolated_queues_explicitly(probe, tmp_path, monkeypatch, capsys):
    entered = []

    def stub(target, include_isolated, repeats):
        entered.append((include_isolated, repeats))
        target.mkdir()
        (target / "probe.json").write_text("{}", encoding="utf-8")
        return {"modes": {}}

    monkeypatch.setattr(probe, "run_probe", stub)
    for flags, name in (([], "default"), (["--include-isolated", "--repeats", "3"], "other")):
        folder = tmp_path / name
        assert probe.main(["--target", str(folder), *flags]) == 0
        assert hash_file(folder / "probe.json") in capsys.readouterr().out
    assert entered == [(False, 1), (True, 3)]


def test_failure_releases_workers_loopback_and_temp_files(probe, tmp_path, monkeypatch):
    before = _owned_threads()

    def reject(*_):
        raise probe.ProbeError("forced")

    monkeypatch.setattr(probe, "_verify", reject)
    with pytest.raises(probe.ProbeError, match="forced"):
        probe.run_probe(tmp_path / "target")
    assert not list(tmp_path.iterdir())
    assert _owned_threads() == before


def test_capacity_failure_of_one_independent_queue_cannot_block_the_other(probe, tmp_path):
    from pitchside_api.errors import ApiError

    steady, short = probe._source_video(tmp_path)
    gate = probe._Gate("cancel_active", True)
    with (
        probe._loopback(steady, short, "cancel_active") as (urls, calls),
        probe.ExitStack() as stack,
    ):
        services = {}
        for alias in ("red", "blue"):
            svc = probe._TimedJobs(
                tmp_path / alias,
                models=probe._Models(gate),
                streams={alias: urls[alias]},
                max_pending=0,
            )
            stack.callback(svc.close)
            services[alias] = svc
        stack.callback(gate.release.set)
        options = {"board": "synthetic", "sample_fps": 10, "max_duration_ms": 1200}
        red, blue = services["red"], services["blue"]
        rid = red.submit_stream("red", **options)["id"]
        assert gate.blocked.wait(15)
        with pytest.raises(ApiError) as exc:
            red.submit_stream("red", **options)
        assert exc.value.status == 429
        with pytest.raises(ApiError) as wrong_alias:
            blue.submit_stream("red", **options)
        assert wrong_alias.value.status == 400
        bid = blue.submit_stream("blue", **options)["id"]
        probe._idle(blue)
        assert blue.get(bid, detail=True)["export_status"] == "ready"
        assert red.get(rid)["status"] == "running"
        assert red.cancel(rid)["status"] == "cancelled"
        gate.release.set()
        probe._idle(red)
        assert red.list_jobs()["total"] == blue.list_jobs()["total"] == 1
        assert calls["red"] >= 1 and calls["blue"] >= 1


def test_aggregate_medians_and_population_variation(probe):
    rows = [
        {
            "resources": dict.fromkeys(
                ("wall_s", "process_cpu_s", "mean_cpu_cores", "overlap_ms", "samples_per_second"), n
            )
        }
        for n in [2, 6, 10]
    ]
    stats = probe._aggregate(rows)["samples_per_second"]
    assert stats["mean"] == stats["median"] == 6
    assert (
        stats["min"] == 2
        and stats["max"] == 10
        and stats["population_stddev"] == pytest.approx((32 / 3) ** 0.5)
    )


def test_source_listeners_have_independent_loopback_ports_and_restore_proxy(probe, monkeypatch):
    import os
    from urllib.parse import urlsplit

    monkeypatch.setenv("HTTP_PROXY", "synthetic-marker")
    with probe._loopback({"red": b"r", "blue": b"b"}, b"short", "healthy") as (urls, calls):
        entries = [urlsplit(url) for url in urls.values()]
        assert all(e.hostname == "127.0.0.1" for e in entries)
        assert len({e.port for e in entries}) == 2
        assert not os.environ.get("HTTP_PROXY")
        assert calls == {"red": 0, "blue": 0}
    assert os.environ["HTTP_PROXY"] == "synthetic-marker"


def test_rss_missing_dependency_is_explicitly_unmeasured(probe, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "psutil", None)
    measure = probe._Measure()
    measure.start()
    data = measure.finish()
    assert data["rss_sample_count"] == 0 and data["sampled_peak_rss_bytes"] is None
    assert data["wall_s"] > 0 and data["process_cpu_s"] >= 0

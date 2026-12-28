"""临时合成归档。模型、硬件及传感器均用确定性夹具，不读取本机训练结果。"""

import importlib
import json
import sys
import threading
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from itertools import count
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json, read_yaml, write_json, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.football import bench, bench_compare, bench_profile
from pitchside_ads.models.card import write_card

HERE = Path(__file__).resolve()
boards = run_path(str(HERE.parents[1] / "eval/test_board_masks.py"))["boards"]
if find_spec("cv2") is not None:
    pilot = run_path(str(HERE.parents[1] / "eval/test_logo_obb.py"))["pilot"]


def _hardware(device="cpu"):
    return {
        "host_fp": fingerprint_of("fixture"),
        "cpu": "fixture-cpu",
        "machine": "x64",
        "logical_cpus": 8,
        "device": device,
        "torch": "fixture",
        "threads": 4,
        "interop_threads": 2,
    }


def _clock(monkeypatch, ns):
    ticks = count(100, ns)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[2] / "scripts"))
    monkeypatch.setattr(bench_profile, "hardware", _hardware)
    monkeypatch.setattr(bench_profile, "_sensor", lambda *_: pytest.fail("不得访问真实传感器"))
    _clock(monkeypatch, 50_000)
    return SimpleNamespace(
        compare=importlib.import_module("compare_football_bench"),
        capture=importlib.import_module("profile_football_bench"),
    )


@pytest.fixture
def val(boards):
    return board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.3, 0.8], device="cpu")


@pytest.fixture
def profile(scripts, val):
    return scripts.capture.measure(val["model"], val["ref"], warmup=2, passes=2)


def _second(boards, scripts, monkeypatch):
    # 数据和输入清单不变，第二个假模型改长边、权重和验证阈值。
    with start_run("train", dataset="board-fixture") as run:
        weights = run.path("best.pt")
        weights.write_bytes(b"another fixture")
        card = replace(
            boards.card,
            ref=run.ref,
            imgsz=640,
            arch="large",
            weights={"best": "best.pt", "md5": hash_file(weights, "md5")},
        )
        run.add_input("dataset", card.dataset)
        run.add_input("dataset_fp", card.dataset_fp)
        write_card(run.dir, card)

    def init(self, path):
        assert Path(path) == weights
        self.names = {0: "board"}

    monkeypatch.setattr(boards.backend, "__init__", init)
    _clock(monkeypatch, 75_000)
    other = board_masks.evaluate_board_masks(card.ref, thresholds=[0.3], device="cpu")
    return scripts.capture.measure(card.ref, other["ref"], warmup=2, passes=2)


def test_compare_from_both_verified_archives_without_inference(
    boards, profile, scripts, monkeypatch, workspace
):
    second = _second(boards, scripts, monkeypatch)
    before = fingerprint_folder(workspace)
    calls = len(boards.calls)
    monkeypatch.setattr(bench, "_measure", pytest.fail)
    monkeypatch.setattr(bench_profile, "hardware", pytest.fail)
    refs = [profile["ref"], second["ref"]]
    out = CliRunner().invoke(scripts.compare.main, ["--strict", *refs])
    assert out.exit_code == 0, (out.output, out.exception)
    report = json.loads(out.output)
    [group] = report["groups"]
    assert group["primary"] == "global_iou"
    assert group["conditions"]["batch"] == 1 and group["conditions"]["half"] is False
    assert "imgsz" not in group["conditions"]
    first, next_row = group["rows"]
    assert first["ref"] == refs[0] and next_row["ref"] == refs[1]
    assert first["accuracy"]["global_iou"] == 1
    assert next_row["accuracy"]["global_iou"] == pytest.approx(2 / 3)
    assert first["model_settings"]["imgsz"] == 320 and next_row["model_settings"]["imgsz"] == 640
    assert next_row["model_settings"]["threshold"] == 0.3
    assert first["timing"]["peak_allocated_bytes"] is None
    assert first["resources"]["sampled_max"]["rss_bytes"] is None
    assert first["resources"]["sensor_read_ms"] is None
    assert first["delta"] is None
    assert next_row["delta"]["accuracy_pp"] == pytest.approx(-100 / 3)
    assert next_row["delta"]["mean_change_pct"] == pytest.approx(50)
    assert next_row["delta"]["p95_change_pct"] == pytest.approx(50)
    assert next_row["delta"]["serial_fps_ratio"] == pytest.approx(2 / 3)
    md = CliRunner().invoke(scripts.compare.main, ["--format", "markdown", *refs])
    assert md.exit_code == 0 and "global_iou" in md.output and "640" in md.output
    assert "—" in md.output
    assert len(boards.calls) == calls and fingerprint_folder(workspace) == before


def test_old_records_have_no_physical_device_evidence(profile, val, scripts):
    raw = bench.benchmark_football(val["model"], val["ref"], warmup=2, passes=2)
    a, b = [scripts.compare.read(ref) for ref in (raw["ref"], profile["benchmark"])]
    result = bench_compare.compare([a, b])
    assert len(result["groups"]) == 2 and result["different_conditions"] == []
    for group in result["groups"]:
        [row] = group["rows"]
        assert row["resources"] is row["delta"] is None
        assert group["missing"] == ["hardware_profile"]
    with pytest.raises(ConfigError, match="hardware_profile"):
        bench_compare.compare([a, b], strict=True)
    with pytest.raises(ConfigError, match="重复"):
        bench_compare.compare([b, scripts.compare.read(profile["ref"])])
    with pytest.raises(ConfigError, match="正式协议"):
        scripts.compare.read(profile["ref"], formal=True)


@pytest.mark.skipif(find_spec("cv2") is None, reason="四角点几何需要 OpenCV")
def test_obb_uses_quad_metrics_instead_of_board_iou(pilot, scripts):
    calibration = logo_obb.evaluate_logo_obb(pilot.card.ref, device="cpu")
    profiled = scripts.capture.measure(pilot.card.ref, calibration["ref"], warmup=1)
    entry = scripts.compare.read(profiled["ref"])
    result = bench_compare.compare([entry])
    [group] = result["groups"]
    assert group["primary"] == "AP50-95" and group["conditions"]["passes"] == 10
    assert group["rows"][0]["accuracy"]["AP50-95"] == calibration["AP50-95"]
    assert "global_iou" not in group["rows"][0]["accuracy"]
    assert entry.bench["half"] is False


def test_full_validation_replay_catches_corruption_missed_by_bench(profile, val, scripts):
    path = runs_dir() / val["ref"] / "config.yaml"
    cfg = read_yaml(path)
    cfg["half"] = True
    write_yaml(path, cfg)
    assert scripts.compare.verify_bench(profile["benchmark"])["ok"]
    with pytest.raises(ConfigError):
        scripts.compare.read(profile["ref"])


@pytest.mark.parametrize("bad", ["test", "simulated", "wrong_model", "alias", "part"])
def test_failed_prechecks_stop_before_measurement(boards, val, scripts, monkeypatch, bad):
    model = boards.card.ref
    source = runs_dir() / val["ref"] / "run.json"
    meta = read_json(source)
    if bad == "test":
        meta["summary"]["part"] = "test"
    elif bad == "simulated":
        meta["simulated"] = True
    elif bad == "wrong_model":
        meta["inputs"]["model"] = "board-fixture/train/20260101-000000-ffff"
    elif bad == "alias":
        model = "alias"
    else:
        meta["inputs"]["calibration"] = val["ref"]
    write_json(source, meta)
    monkeypatch.setattr(bench_profile, "hardware", pytest.fail)
    monkeypatch.setattr(bench, "benchmark_football", pytest.fail)
    monkeypatch.setattr(scripts.compare, "verify_validation", pytest.fail)
    with pytest.raises(PitchsideError):
        scripts.capture.measure(model, val["ref"])
    assert not (runs_dir() / "board-fixture" / "football-bench").exists()


@pytest.mark.parametrize(
    "field",
    [
        "host_fp",
        "warmup",
        "passes",
        "image_order_fp",
        "input_images_fp",
        "cpu",
        "threads",
        "sample_ms",
        "device",
        "code",
    ],
)
def test_incompatible_conditions_do_not_share_deltas(scripts, profile, field):
    first = scripts.compare.read(profile["ref"])
    second = deepcopy(first)
    second.bench["ref"] += "-other"
    if field in {"host_fp", "cpu", "threads"}:
        for key in ("hardware_before", "hardware_after"):
            second.profile["runtime"][key][field] = 6 if field == "threads" else "different"
    elif field == "sample_ms":
        second.profile["sample_ms"] = 500
        second.profile["stats"]["samples"] = 2
    elif field == "code":
        second.metadata["code"]["git_commit"] = "other"
    elif field == "device":
        for record in (second.bench, second.verified, second.validation):
            record[field] = "cuda:7"
    elif field == "passes":
        second.bench[field] += 1
        second.bench["repeat"] += second.bench["images"]
    elif field == "warmup":
        second.bench[field] += 1
    else:
        second.bench[field] = "other"
    result = bench_compare.compare([first, second])
    assert len(result["groups"]) == 2
    assert result["different_conditions"]
    if field == "threads":
        assert "hardware_after.threads" in result["different_conditions"]
    elif field == "sample_ms":
        assert "sampling.sample_ms" in result["different_conditions"]
    assert all(g["rows"][0]["delta"] is None for g in result["groups"])
    with pytest.raises(ConfigError, match="拒绝合表"):
        bench_compare.compare([first, second], strict=True)


@pytest.mark.parametrize(
    "bad", ["calibration", "half", "batch", "weights_sha256", "threshold", "predictions_sha256"]
)
def test_conflicting_accuracy_and_benchmark_not_joined(scripts, profile, bad):
    item = scripts.compare.read(profile["ref"])
    item.bench[bad] = {"batch": 2, "half": True, "threshold": 0.125}.get(bad, "wrong")
    with pytest.raises(ConfigError):
        bench_compare.compare([item])


def _window():
    runtime = {
        "hardware_before": _hardware(),
        "hardware_after": _hardware(),
        "sample_ms": 100,
        "psutil": "fixture",
        "duration_ns": 500_000_000,
        "call_ns": 490_000_000,
        "cpu_ns": 750_000_000,
    }
    rows = [
        {
            "at_ns": at * 1_000_000,
            "cost_ns": cost * 1_000_000,
            "cpu_ns": at * 1_500_000,
            "process_cpu_pct_one_core": None if at == 0 else 150.0,
            "rss_bytes": rss,
            "cpu_temp_c": temp,
            "cuda_allocated_bytes": None,
            "gpu_temp_c": None,
        }
        for at, cost, rss, temp in [(0, 2, 20, None), (100, 3, 21, 41.5), (225, 1, 19, 43.0)]
    ]
    return runtime, rows


def test_resource_statistics_and_missing_samples():
    bench_row = {"device": "cpu", "mean_s": 0.001, "repeat": 10}
    runtime, rows = _window()
    stats = bench_profile.statistics_for(bench_row, runtime, rows)
    assert stats["samples"] == 3
    assert stats["sensor_read_ms"] == 6 and stats["sensor_read_pct_window"] == 1.2
    assert stats["interval_ms"] == {"min": 100, "median": 112.5, "max": 125}
    assert stats["process_cpu_pct_one_core"] == 150
    assert stats["readings"]["cpu_temp_c"] == 2
    assert stats["sampled_max"] == {
        "cpu_temp_c": 43.0,
        "gpu_temp_c": None,
        "rss_bytes": 21,
        "cuda_allocated_bytes": None,
    }
    stats = bench_profile.statistics_for(bench_row, runtime, [])
    assert stats["sensor_read_ms"] is None and stats["interval_ms"]["max"] is None
    assert all(v is None for v in stats["sampled_max"].values())


@pytest.mark.parametrize(
    "corrupt",
    [
        "cost",
        "nan",
        "overlap",
        "gap",
        "timer",
        "cpu",
        "cpu_pct",
        "absent",
        "gpu",
        "disabled",
        "hardware",
    ],
)
def test_invalid_sampling_records(corrupt):
    runtime, rows = _window()
    if corrupt == "cost":
        rows[2]["cost_ns"] = -1
    elif corrupt == "nan":
        rows[0]["cpu_temp_c"] = float("nan")
    elif corrupt == "overlap":
        rows[1]["at_ns"] = 1
    elif corrupt == "gap":
        rows[2]["at_ns"] = runtime["duration_ns"] + 1
    elif corrupt == "timer":
        runtime["call_ns"] = 1
    elif corrupt == "cpu":
        rows[2]["cpu_ns"] = 1
    elif corrupt == "cpu_pct":
        rows[1]["process_cpu_pct_one_core"] = 99.9
    elif corrupt == "absent":
        runtime["psutil"] = None
    elif corrupt == "gpu":
        rows[0]["cuda_allocated_bytes"] = 1
    elif corrupt == "disabled":
        runtime["sample_ms"] = 0
    else:
        runtime["hardware_after"]["host_fp"] = fingerprint_of("another host")
    with pytest.raises(ConfigError):
        bench_profile.statistics_for({"device": "cpu", "mean_s": 0.001, "repeat": 3}, runtime, rows)


def test_real_worker_uses_only_stub_sensors_and_always_joins(scripts, monkeypatch):
    first = threading.Event()

    def read():
        first.set()
        return {
            "rss_bytes": 50,
            "cpu_temp_c": None,
            "cuda_allocated_bytes": None,
            "gpu_temp_c": None,
        }

    def work():
        assert first.wait(timeout=3)
        return {"ok": True}

    monkeypatch.setattr(bench_profile, "_sensor", lambda *_: (read, "stub"))
    result, runtime, rows = bench_profile.observe(work, device="cpu", sample_ms=5000)
    assert result["ok"] and rows and rows[0]["rss_bytes"] == 50
    assert runtime["duration_ns"] >= runtime["call_ns"] > 0

    def failed():
        raise ConfigError("模拟中断")

    with pytest.raises(ConfigError, match="模拟中断"):
        bench_profile.observe(failed, device="cpu", sample_ms=5000)
    assert not any(t.name == "football-resources" for t in threading.enumerate())


def test_overhead_compares_same_candidate_only(scripts, profile, monkeypatch, boards):
    _clock(monkeypatch, 60_000)
    measured = bench.benchmark_football(boards.card.ref, profile["validation"], warmup=2, passes=2)
    folder, item = scripts.compare.audit_benchmark(measured["ref"])
    sampled = bench_profile.save(item.bench, folder, *_window())
    base, with_sensor = [scripts.compare.read(r["ref"]) for r in (profile, sampled)]
    report = bench_compare.compare([base, with_sensor], overhead=True)
    assert report["overhead_pair"]["interval_ms"] == 100
    [group] = report["groups"]
    assert group["rows"][1]["delta"]["mean_change_pct"] == pytest.approx(20)
    assert group["rows"][1]["resources"]["sensor_read_pct_window"] == pytest.approx(1.2)
    with pytest.raises(ConfigError, match="顺序"):
        bench_compare.compare([with_sensor, base], overhead=True)
    other = scripts.compare.read(_second(boards, scripts, monkeypatch)["ref"])
    with pytest.raises(ConfigError, match="同模型"):
        bench_compare.compare([other, with_sensor], overhead=True)


@pytest.mark.parametrize("problem", ["original", "snapshot", "tail", "summary", "crosslink"])
def test_reject_tampered_resource_archives(scripts, profile, problem):
    folder = runs_dir() / profile["ref"]
    metric, raw = folder / "metrics.json", folder / "resources.jsonl"
    meta = read_json(folder / "run.json")
    if problem == "original":
        path = runs_dir() / profile["benchmark"] / "run.json"
        bench_meta = read_json(path)
        bench_meta["env"]["os"] = "changed"
        write_json(path, bench_meta)
    elif problem == "snapshot":
        profile["runtime"]["hardware_after"]["cpu"] = "other"
    elif problem == "tail":
        raw.write_bytes(b'{"unfinished"')
        profile["samples_sha256"] = hash_file(raw)
    elif problem == "summary":
        profile["stats"]["process_cpu_pct_one_core"] += 1
        meta["summary"]["process_cpu_pct_one_core"] += 1
    else:
        meta["inputs"]["model"] = "other"
    write_json(metric, profile)
    meta["summary"]["metrics_sha256"] = hash_file(metric)
    write_json(folder / "run.json", meta)
    with pytest.raises(PitchsideError):
        scripts.compare.read(profile["ref"])


def test_original_missing_hashes_allow_individual_read_only(scripts, val, monkeypatch):
    path = runs_dir() / val["ref"]
    meta = read_json(path / "run.json")
    for key in ("predictions_sha256", "masks_fp"):
        del val[key]
    write_json(path / "metrics.json", val)
    meta["summary"]["metrics_sha256"] = hash_file(path / "metrics.json")
    write_json(path / "run.json", meta)
    raw = bench.benchmark_football(val["model"], val["ref"], warmup=2, passes=2)
    item = scripts.compare.read(raw["ref"])
    [group] = bench_compare.compare([item])["groups"]
    assert "validation_original_hashes" in group["missing"]
    monkeypatch.setattr(bench_profile, "observe", pytest.fail)
    with pytest.raises(ConfigError, match="原始逐帧摘要"):
        scripts.capture.measure(val["model"], val["ref"])


@pytest.mark.parametrize("gpu_uuid", ["GPU-ab12", "GPU-0000-0000", None])
def test_hardware_identity_only_with_fixture_framework(monkeypatch, gpu_uuid):
    gpu = SimpleNamespace(name="example", uuid=gpu_uuid, total_memory=10)
    torch = SimpleNamespace(
        __version__="fixture",
        get_num_threads=lambda: 1,
        get_num_interop_threads=lambda: 2,
        cuda=SimpleNamespace(
            get_device_properties=lambda name: gpu if name == "cuda:0" else pytest.fail(name)
        ),
        version=SimpleNamespace(cuda="fixture-cuda"),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=True),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(bench_profile.platform, "node", lambda: "fake-name")
    monkeypatch.setattr(bench_profile.platform, "machine", lambda: "fixture")
    monkeypatch.setattr(bench_profile.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(bench_profile, "_cpu_name", lambda: "fixture cpu")
    assert "gpu" not in bench_profile.hardware("cpu")
    info = bench_profile.hardware("cuda:0")
    assert "fake-name" not in str(info) and "ab12" not in str(info.get("gpu_uuid"))
    assert info["host_fp"] == fingerprint_of(["football-host-v1", "fake-name"])
    assert info["gpu_uuid_fp"] == (
        fingerprint_of(["football-gpu-v1", "gpu-ab12"]) if gpu_uuid == "GPU-ab12" else None
    )
    assert info["matmul_tf32"] is False and info["cudnn_tf32"] is True


def test_sensor_uses_only_matched_labels_and_absence_is_explicit(monkeypatch):
    psutil = SimpleNamespace(
        __version__="fixture",
        Process=lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=99)),
        sensors_temperatures=lambda: {
            "acpitz": [SimpleNamespace(current=100)],
            "coretemp": [SimpleNamespace(current=40), SimpleNamespace(current=43.5)],
        },
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    read, version = bench_profile._sensor("cpu")
    assert version == "fixture"
    assert read() == {
        "rss_bytes": 99,
        "cpu_temp_c": 43.5,
        "cuda_allocated_bytes": None,
        "gpu_temp_c": None,
    }
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(memory_allocated=lambda _: 64))
    )
    read, version = bench_profile._sensor("cuda:1")
    assert version is None
    assert read() == {
        "rss_bytes": None,
        "cpu_temp_c": None,
        "cuda_allocated_bytes": 64,
        "gpu_temp_c": None,
    }


@pytest.mark.parametrize("field", ["gpu_uuid_fp", "gpu_bytes", "matmul_tf32", "cudnn_tf32"])
def test_same_gpu_model_can_be_incompatible(profile, scripts, field):
    first = scripts.compare.read(profile["ref"])
    for record in (first.bench, first.verified, first.validation):
        record["device"] = "cuda:0"
    first.bench.update(gpu="example", torch="fixture", cuda="fixture-cuda", cuda_synchronize=True)
    for key in ("hardware_before", "hardware_after"):
        first.profile["runtime"][key].update(
            device="cuda:0",
            gpu="example",
            gpu_uuid_fp=fingerprint_of("one"),
            gpu_bytes=100,
            cuda="fixture-cuda",
            matmul_tf32=False,
            cudnn_tf32=True,
        )
    second = deepcopy(first)
    second.bench["ref"] += "-other"
    for key in ("hardware_before", "hardware_after"):
        second.profile["runtime"][key][field] = {
            "gpu_uuid_fp": fingerprint_of("two"),
            "gpu_bytes": 200,
            "matmul_tf32": True,
            "cudnn_tf32": False,
        }[field]
    result = bench_compare.compare([first, second])
    assert "hardware_before." + field in result["different_conditions"]
    assert all(g["rows"][0]["delta"] is None for g in result["groups"])
    with pytest.raises(ConfigError, match=field):
        bench_compare.compare([first, second], strict=True)
    first.profile["runtime"]["hardware_after"]["gpu_uuid_fp"] = None
    with pytest.raises(ConfigError, match="gpu_uuid_fp"):
        bench_compare.compare([first], strict=True)


def test_zero_samples_and_absent_primary_never_compare(profile, scripts):
    first = scripts.compare.read(profile["ref"])
    first.profile["sample_ms"] = 100
    first.verified["global_iou"] = None
    [group] = bench_compare.compare([first])["groups"]
    assert set(group["missing"]) == {"resource_samples", "primary_accuracy"}
    assert group["rows"][0]["accuracy"]["global_iou"] is None
    with pytest.raises(ConfigError, match="resource_samples"):
        bench_compare.compare([first], strict=True)

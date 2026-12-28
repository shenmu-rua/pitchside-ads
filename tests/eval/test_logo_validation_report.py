"""固定合成四角真值，仅走 CPU 几何复核，不读取用户的模型和实验目录。"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from xml.etree import ElementTree

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.eval import logo_obb as obb
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.eval.logo_figures import write_report
from pitchside_ads.eval.logo_validation import Validation, build_report

A = (10, 15, 120, 15, 120, 35, 10, 35)
B = (150, 35, 210, 35, 210, 85, 150, 85)
C = (30, 50, 110, 50, 110, 78, 30, 78)
D = (14, 45, 120, 50, 115, 83, 10, 78)
OFF = (70, 50, 150, 50, 150, 78, 70, 78)
EMPTY = (240, 100, 290, 100, 290, 115, 240, 115)


def _sha(key):
    return hashlib.sha256(key.encode()).hexdigest()


def _obj(q):
    x, y = q[::2], q[1::2]
    return Obj("logo", Box(min(x), min(y), max(x), max(y)), polygons=(q,))


def _fixed(seed, variant):
    data = [
        (
            "101",
            [A, B],
            [
                (0.99, A),
                (0.98, A),
                (0.70, EMPTY),
                (0.60, EMPTY),
                (0.55, EMPTY),
                (0.40, EMPTY),
                (0.19, B),
            ],
        ),
        ("101", [C], [(0.97, C if variant and seed != 2026 else OFF)]),
        ("202", [D, A, B, EMPTY], [(0.95, D), (0.93, A), (0.91, B), (0.89, EMPTY)]),
        ("202", [], [(0.96, EMPTY)]),
    ]
    rows, matches, sizes = [], [], {}
    for i, (game, truth, boxes) in enumerate(data):
        sid = f"val/{game}/{game}_{i:06}_00.png"
        sizes[sid] = (320, 180)
        sample = Sample(
            sid, 320, 180, "labeled" if truth else "no_objects", tuple(map(_obj, truth))
        )
        match, row = obb._match(sample, [("logo", s, q) for s, q in boxes])
        matches.append(match)
        rows.append(row)
    threshold = obb._best_f1(matches)
    metrics = obb._summarize(matches, rows, threshold)
    metrics["by_game"] = {
        game: obb._summarize(matches[k : k + 2], rows[k : k + 2], threshold)
        for k, game in ((0, "101"), (2, "202"))
    }
    uid = f"20010101-00000{int(variant)}-{seed:04x}"
    ref = f"football-logo-ee/obb-eval/{uid}"
    metrics.update(
        ref=ref,
        model=f"football-logo-ee/train/{uid}",
        dataset="football-logo-ee@fixture",
        geometry=obb.GEOMETRY,
        part="val",
        task="obb",
        arch="unit-test",
        predictor="fixture",
        simulated=False,
        operator=">=",
        half=False,
        thresholds_from=ref,
        device="cpu",
        imgsz=320,
        params={"imgsz": 320, "conf": 0.001},
        dataset_fp="dataset",
        split_fp="split",
        recipe_fp=f"recipe-{variant}",
        selection="max(F1@0.50, threshold)",
        iou_thresholds=list(obb.IOU_THRESHOLDS),
        weights_sha256=_sha(ref),
        predictions_sha256=_sha("pred-" + ref),
    )
    metrics["comparable"] = fingerprint_of(
        [metrics[k] for k in ("geometry", "dataset", "split_fp", "part", "params")]
    )
    return Validation(
        seed,
        f"config-{variant}",
        {"git_commit": "fixture"},
        {"git_commit": "fixture"},
        _sha("metric-" + ref),
        metrics,
        rows,
        sizes,
    )


@pytest.fixture(scope="module")
def fixed():
    pytest.importorskip("cv2")
    return {
        "candidate": [_fixed(s, True) for s in SEEDS],
        "base": [_fixed(s, False) for s in reversed(SEEDS)],
    }


def _report(fixed):
    return build_report(fixed, baseline="base")


def test_true_quads_and_paired_differences(fixed):
    before = deepcopy(fixed)
    report = _report(fixed)
    assert fixed == before
    assert list(report["groups"]) == ["base", "candidate"]
    base = report["groups"]["base"]
    trial = report["groups"]["candidate"]
    assert [r["seed"] for r in base["runs"]] == list(SEEDS)
    r = base["runs"][0]
    assert (r["tp"], r["fp"], r["fn"], r["threshold"]) == (5, 3, 2, 0.89)
    assert r["misses"] == {
        "competition": 0,
        "below_threshold": 1,
        "poor_localization": 1,
        "no_nearby_active": 0,
    }
    assert r["fp_types"] == {"background": 1, "duplicate": 1, "poor_localization": 1}
    assert base["missed_by_all_seeds"] == 2 and trial["missed_by_all_seeds"] == 1
    assert trial["paired_objects"] == {"recovered": [1, 1, 0], "lost": [0, 0, 0]}
    assert trial["stats"]["tp"]["delta"]["mean"] == pytest.approx(2 / 3)
    assert trial["stats"]["tp"]["delta"]["sd"] == pytest.approx(stdev([1, 1, 0]))
    assert base["weakest_recall50"]["game"] == [{"level": "101", "gt": 3, "recall50": 1 / 3}]
    assert len(report["recall_points"]) == 101
    for group in report["groups"].values():
        for one in group["runs"]:
            assert one["curve"] == sorted(one["curve"], reverse=True)
            assert mean(one["curve"]) == pytest.approx(one["AP50"])
        assert mean(v["mean"] for v in group["curve"]) == pytest.approx(
            group["stats"]["AP50"]["mean"]
        )
        for scene in group["scenes"]:
            if scene["dimension"] != "game":
                assert "fp50" not in scene["stats"] and "fp_types" not in scene
            if not scene["gt"]:
                assert scene["stats"]["recall50"]["mean"] is None


def test_same_score_uses_stable_ap_and_whole_threshold():
    from pitchside_ads.eval.logo_validation import _curve

    data = [
        {
            "detections": [{"score": 0.7, "match50": k} for k in ("fp", "tp")],
            "ground_truth": [{"ignored": False}],
        }
    ]
    metrics = {"images": 1, "instances": 1, "threshold": 0.7, "AP50": 0.5}
    assert _curve(data, metrics) == [0.5] * 101
    data[0]["detections"].reverse()
    with pytest.raises(ConfigError, match="AP50"):
        _curve(data, metrics)
    assert _curve(data, {**metrics, "AP50": 1}) == [1.0] * 101


@pytest.mark.parametrize(
    "error",
    [
        "seed",
        "duplicate",
        "empty",
        "group",
        "mismatch",
        "config",
        "device",
        "recipe",
        "foreign",
        "simulated",
        "test",
        "ap",
        "wrong_match",
        "missing_game",
        "bad_threshold",
        "mixed_sizes",
        "changed_truth",
        "labels",
        "unverified",
        "fp",
        "reused_weights",
        "reused_model",
        "other_dataset",
        "signature",
        "wrong_game",
    ],
)
def test_reject_invalid_input(fixed, error):
    groups = deepcopy(fixed)
    rows = groups["candidate"]
    v = rows[0]
    m = v.metrics
    if error == "seed":
        rows[0] = replace(v, seed=77)
    if error == "duplicate":
        rows[0] = rows[1]
    if error == "empty":
        rows.clear()
    if error == "group":
        groups["BASE"] = groups.pop("candidate")
    if error == "mismatch":
        m["imgsz"] = 352
    if error == "config":
        rows[0] = replace(v, config_fp="unrelated")
    if error == "device":
        m["device"] = "elsewhere"
    if error == "recipe":
        m["recipe_fp"] = "different"
    if error == "foreign":
        m["thresholds_from"] = rows[1].metrics["ref"]
    if error == "simulated":
        m["simulated"] = True
    if error == "test":
        m["part"] = "test"
    if error == "ap":
        m["AP50"] = 0.123
    if error == "wrong_match":
        v.rows[0]["detections"][0]["match50"] = "fp"
    if error == "missing_game":
        del m["by_game"]["202"]
    if error == "bad_threshold":
        m["threshold"] = 0.1
    if error == "mixed_sizes":
        v.sizes[v.rows[0]["image"]] = (300, 200)
    if error == "changed_truth":
        v.rows[0]["ground_truth"][0]["quad"] = B
    if error == "labels":
        v.rows[0]["image"] = "test/101/f.png"
    if error == "unverified":
        rows[0] = replace(v, metrics_sha256="")
    if error == "fp":
        m["fp"] += 1
    if error == "reused_weights":
        m["weights_sha256"] = groups["base"][0].metrics["weights_sha256"]
    if error == "reused_model":
        m["model"] = groups["base"][0].metrics["model"]
    if error == "other_dataset":
        m["dataset_fp"] = "elsewhere"
    if error == "signature":
        m["comparable"] = "different"
    if error == "wrong_game":
        m["by_game"]["202"]["tp"] += 1
    with pytest.raises(ConfigError):
        _report(groups)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_svg_and_source_tables_match_the_same_report(fixed, tmp_path):
    report = _report(fixed)
    sha = write_report(report, tmp_path)
    assert sha == hash_file(tmp_path / "manifest.json")
    manifest = _read(tmp_path / "manifest.json")
    assert manifest["part"] == "val" and len(manifest["sha256"]) == 11
    assert report == _read(tmp_path / "report.json")
    for name, pin in manifest["sha256"].items():
        path = tmp_path / name
        assert pin == hash_file(path)
        if name.endswith(".svg"):
            tree = ElementTree.parse(path).getroot()
            assert tree.tag == "{http://www.w3.org/2000/svg}svg"
            assert all(
                t.tag.rsplit("}", 1)[-1]
                in ("svg", "text", "g", "title", "desc", "rect", "line", "path")
                for t in tree.iter()
            )
            assert not tree.findall(".//{*}image")
            assert "base" in "".join(tree.itertext()) and "candidate" in "".join(tree.itertext())
            width, height = int(tree.attrib["width"]), int(tree.attrib["height"])
            for text in tree.findall(".//{*}text"):
                assert 0 < float(text.attrib["x"]) < width and 0 < float(text.attrib["y"]) < height
                assert float(text.attrib["font-size"]) >= 16
    with (tmp_path / "pr50.csv").open(encoding="utf-8-sig", newline="") as stream:
        points = list(csv.DictReader(stream))
        assert len(points) == 202
        for name, g in report["groups"].items():
            values = [v for v in points if v["group"] == name]
            assert mean(float(v["mean"]) for v in values) == pytest.approx(
                g["stats"]["AP50"]["mean"]
            )
    with (tmp_path / "seeds.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 and rows[0]["seed"] == "42" and rows[0]["fp"] == "3"
    with (tmp_path / "errors.csv").open(encoding="utf-8-sig", newline="") as stream:
        totals = [
            v for v in csv.DictReader(stream) if v["dimension"] == "all" and v["group"] == "base"
        ]
    assert len(totals) == 7
    assert sum(float(v["mean"]) for v in totals if v["kind"] == "misses") == 2
    assert sum(float(v["mean"]) for v in totals if v["kind"] == "fp_types") == 3
    assert "无固定分母" in (tmp_path / "confusion.svg").read_text(encoding="utf-8")
    assert "短边 &lt; 32 px" in (tmp_path / "scenes.svg").read_text(encoding="utf-8")
    with pytest.raises(ConfigError):
        write_report(report, tmp_path)


def test_single_arm_and_empty_groups(fixed, tmp_path):
    one = _report({"base": fixed["base"]})
    write_report(one, tmp_path)
    assert len(_read(tmp_path / "report.json")["groups"]) == 1
    with pytest.raises(ConfigError):
        _report({})
    with pytest.raises(ConfigError):
        _report({"base": fixed["base"], "=evil": fixed["candidate"]})


@pytest.fixture
def command(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    mod = importlib.import_module("plot_logo_validation")
    monkeypatch.setattr(mod, "runs_dir", lambda: tmp_path / "reserved")
    return mod


def test_cli_whole_submission_and_no_overwrite(fixed, command, monkeypatch, tmp_path):
    args = ["--baseline", "base", "--target", str(tmp_path / "paper")]
    refs = {}
    for name, rows in fixed.items():
        args.extend(["--group", name])
        for v in rows:
            refs[v.metrics["ref"]] = v
            args.append(v.metrics["ref"])
    monkeypatch.setattr(command, "_load", refs.__getitem__)
    cli = CliRunner()
    outcome = cli.invoke(command.main, args)
    assert outcome.exit_code == 0, outcome.output
    path = tmp_path / "paper/manifest.json"
    pin = hash_file(path)
    assert pin in outcome.output
    assert cli.invoke(command.main, args).exit_code != 0 and hash_file(path) == pin
    args[3] = str(tmp_path / "reserved/forbidden")
    assert cli.invoke(command.main, args).exit_code != 0
    assert not (tmp_path / "reserved/forbidden").exists()
    args[3] = str(tmp_path / "fail")
    args[-1] = args[-2]
    assert cli.invoke(command.main, args).exit_code != 0 and not (tmp_path / "fail").exists()


def test_phase_guard_precedes_metrics(command, monkeypatch, tmp_path):
    monkeypatch.setattr(command, "run_dir", lambda *_: tmp_path)
    monkeypatch.setattr(
        command, "read_yaml", lambda _: {"task": "obb", "part": "test", "simulated": False}
    )
    monkeypatch.setattr(
        command, "_validated", lambda _: pytest.fail("不得访问其他分区的预测或指标")
    )
    with pytest.raises(ConfigError):
        command._load("football-logo-ee/obb-eval/20010101-000000-0001")
    with pytest.raises(ConfigError):
        command._load("other/obb-eval/20010101-000000-0001")


def test_cli_checks_verified_metadata(command, monkeypatch, tmp_path, fixed):
    from pitchside_ads.common.fileio import write_yaml

    example = fixed["base"][0]
    m = example.metrics
    val, training = tmp_path / "val", tmp_path / "model"
    write_json(val / "metrics.json", m)
    pin = hash_file(val / "metrics.json")
    write_yaml(val / "config.yaml", {"part": "val", "task": "obb", "simulated": False})
    write_yaml(
        training / "config.yaml",
        {"dataset": m["dataset"], "framework": {"imgsz": 320, "seed": example.seed}},
    )
    proof = {
        "part": "val",
        "ref": m["ref"],
        "ok": True,
        "archived_hashes": True,
        "metrics_sha256": pin,
        "predictions_sha256": m["predictions_sha256"],
    }
    infos = {
        m["ref"]: (val, {"code": {"git_commit": "val"}, "summary": {"metrics_sha256": pin}}),
        m["model"]: (
            training,
            {
                "dataset": "football-logo-ee",
                "code": {"git_commit": "train"},
                "inputs": {k: m[k] for k in ("dataset_fp", "recipe_fp")},
            },
        ),
    }
    monkeypatch.setattr(command, "run_dir", lambda *_: val)
    monkeypatch.setattr(command, "_validated", lambda _: (proof, example.rows, example.sizes, m))
    monkeypatch.setattr(command, "_run", lambda name, _: infos[name])
    result = command._load(m["ref"])
    assert (
        result.seed == example.seed
        and result.metrics_sha256 == pin
        and result.train_code["git_commit"] == "train"
    )
    proof["archived_hashes"] = False
    with pytest.raises(ConfigError):
        command._load(m["ref"])
    proof["archived_hashes"] = True
    write_json(val / "metrics.json", {"changed": True})
    with pytest.raises(ConfigError):
        command._load(m["ref"])


def test_atomic_failure(fixed, command, monkeypatch, tmp_path):
    refs = [v.metrics["ref"] for v in fixed["base"]]

    def fail_late(ref):
        if ref == refs[-1]:
            raise ConfigError("third archive invalid")
        return fixed["base"][refs.index(ref)]

    monkeypatch.setattr(command, "_load", fail_late)
    with pytest.raises(ConfigError, match="third archive"):
        command.run([("base", *refs)], "base", tmp_path / "partial")
    assert not (tmp_path / "partial").exists()


def test_real_verifier_recomputes_the_fixed_quads_before_cli_output(
    command, fixed, tmp_path, monkeypatch
):
    """只替换数据与模型的物理来源，运行平台原有配置、逐图匹配、摘要和 CLI 核验。"""
    from types import SimpleNamespace

    from pitchside_ads.common.fileio import write_jsonl, write_yaml
    from pitchside_ads.eval.service import EvalParams

    verifier = importlib.import_module("verify_football_eval")
    fixtures = tmp_path / "synthetic"

    def locate(stage, run_id, dataset):
        return fixtures / dataset / stage / run_id

    monkeypatch.setattr(command, "run_dir", locate)
    monkeypatch.setattr(verifier, "run_dir", locate)
    targets = {}
    refs = []
    for item in fixed["base"]:
        m = deepcopy(item.metrics)
        refs.append(m["ref"])
        dataset, stage, uid = m["ref"].split("/")
        archive = locate(stage, uid, dataset)
        training = locate("train", uid, dataset)
        defaults = EvalParams()
        m["params"] = {
            "conf": defaults.conf,
            "iou": defaults.iou,
            "batch": 1,
            "imgsz": 320,
            "device": "cpu",
            "rect": True,
            "max_det": verifier.MAX_DETS,
        }
        m["games"] = {"val": ["101", "202"]}
        m["comparable"] = fingerprint_of(
            [m[k] for k in ("geometry", "dataset", "split_fp", "part", "params")]
        )
        write_jsonl(archive / "predictions.jsonl", item.rows)
        m["predictions_sha256"] = hash_file(archive / "predictions.jsonl")
        write_json(archive / "metrics.json", m)
        identity = {
            k: m[k]
            for k in (
                "dataset",
                "model",
                "weights_sha256",
                "geometry",
                "arch",
                "imgsz",
                "recipe_fp",
                "predictor",
                "games",
                "dataset_fp",
                "split_fp",
            )
        }
        samples = []
        for row in item.rows:
            objects = tuple(_obj(g["quad"]) for g in row["ground_truth"])
            samples.append(
                Sample(row["image"], 320, 180, "labeled" if objects else "no_objects", objects)
            )
        targets[m["model"]] = SimpleNamespace(
            part="val",
            samples=samples,
            identity=identity,
            model=SimpleNamespace(card=SimpleNamespace(weights={})),
        )
        config = {
            **identity,
            **{
                k: m[k]
                for k in (
                    "part",
                    "task",
                    "operator",
                    "half",
                    "simulated",
                    "params",
                    "iou_thresholds",
                )
            },
        }
        write_yaml(archive / "config.yaml", config)
        write_yaml(
            training / "config.yaml",
            {"dataset": m["dataset"], "framework": {"imgsz": 320, "seed": item.seed}},
        )
        info = {
            "run_id": uid,
            "dataset": dataset,
            "error": None,
            "status": "succeeded",
            "code": {"git_commit": "test-only"},
        }
        write_json(
            training / "run.json",
            {
                **info,
                "ref": m["model"],
                "stage": "train",
                "inputs": {k: m[k] for k in ("recipe_fp", "dataset_fp")},
            },
        )
        summary = {
            k: m[k]
            for k in (
                "images",
                "instances",
                "AP50",
                "AP50-95",
                "threshold",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "F1",
                "part",
            )
        }
        summary["metrics_sha256"] = hash_file(archive / "metrics.json")
        write_json(
            archive / "run.json",
            {
                **info,
                "ref": m["ref"],
                "stage": stage,
                "summary": summary,
                "inputs": {
                    k: m[k]
                    for k in (
                        "model",
                        "dataset",
                        "dataset_fp",
                        "split_fp",
                        "weights_sha256",
                        "comparable",
                    )
                },
            },
        )
    monkeypatch.setattr(verifier, "_target", lambda model, *_: targets[model])
    monkeypatch.setattr(obb, "_identity", lambda target: target.identity)
    cli = CliRunner()
    options = ["--baseline", "base", "--group", "base", *refs, "--target"]
    invocation = cli.invoke(command.main, [*options, str(tmp_path / "figures")])
    assert invocation.exit_code == 0, invocation.output
    assert _read(tmp_path / "figures/report.json")["groups"]["base"]["stats"]["tp"]["mean"] == 5
    # 修改已核验的预测文件，即使摘要表未改也不能再次出图。
    with (archive / "predictions.jsonl").open("ab") as stream:
        stream.write(b" ")
    fail = cli.invoke(command.main, [*options, str(tmp_path / "invalid")])
    assert fail.exit_code == 1 and "predictions_sha256" in fail.output
    assert not (tmp_path / "invalid").exists()

"""G32 只读归档验收。固定合成计数与四角点，临时工作区中没有图像、权重或发布树。"""

from __future__ import annotations

import csv
import importlib
import shutil
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import (
    read_json,
    read_jsonl,
    read_yaml,
    write_json,
    write_jsonl,
    write_yaml,
)
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.eval.football_selection import (
    ALL_BOARD_GROUPS,
    ALL_LOGO_GROUPS,
    CONTEXT_GROUPS,
    PARENT_GROUPS,
    SEEDS,
    context_conditions,
)
from pitchside_ads.eval.metrics import IOU_THRESHOLDS
from pitchside_ads.models import board_context, board_union

ROOT = Path(__file__).resolve().parents[2]
CODE = {"dirty": False, "git_commit": "abc1234", "lock": "sha256:" + "3" * 64}


@pytest.fixture
def script(workspace, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = importlib.import_module("report_football_ablation")
    shutil.copytree(
        ROOT / "configs" / "train",
        workspace / "configs" / "train",
        dirs_exist_ok=True,
        ignore=lambda _folder, names: [n for n in names if not n.startswith("football-")],
    )
    # 仅在构造合成配置时提供框架默认项。测试不导入训练框架。
    monkeypatch.setattr(
        module.selector.TRAINERS.get("ultralytics"),
        "defaults",
        lambda self: {
            "degrees": 0.0,
            "other_default": False,
            "val": True,
            "split": "val",
            "fraction": 1.0,
            "nbs": 64,
            "mosaic": 1.0,
            "close_mosaic": 10,
        },
    )
    monkeypatch.setattr(
        module,
        "FINGERPRINTS",
        {
            task: (fingerprint_of(["test-fixture", task]), fingerprint_of(["validation", task]))
            for task in ("board", "logo")
        },
    )
    monkeypatch.setattr(module.selector, "INITIAL", {"board": "a" * 64, "logo": "b" * 64})
    return module


def _table(target, name):
    with (target / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _info(ref, inputs, summary, **more):
    dataset, stage, uid = ref.split("/")
    return dict(
        ref=ref,
        dataset=dataset,
        stage=stage,
        run_id=uid,
        status="succeeded",
        error=None,
        inputs=inputs,
        summary=summary,
        code=CODE,
        **more,
    )


def _board(config, hit, target):
    frames = []
    for i in range(100):
        scene = "board+net+occlusion" if i < 56 else "board+occlusion"
        frames.append(
            dict(
                image=f"valid/{i:03d}.png",
                scene=scene,
                target_pixels=target,
                predicted_pixels=hit + 3,
                intersection=hit,
                union=target + 3,
                iou=hit / (target + 3),
            )
        )
    scores = board_masks._metrics(frames)
    sweep = [dict(threshold=t, **scores) for t in config["thresholds"]]
    keys = ("schema", "part", "dataset", "split_fp", "params", "thresholds")
    extra = dict(
        selection="max(global_iou, threshold)",
        sweep=sweep,
        geometry="visible_board_mask_union",
        task="segment",
        simulated=False,
        scenes=board_masks._by_scene(frames),
        comparable=fingerprint_of({key: config[key] for key in keys}),
        masks_fp=fingerprint_of(["synthetic", hit]),
    )
    return sweep[-1], extra, frames


def _logo(config):
    pytest.importorskip("cv2")
    pairs = []
    for i in range(13):
        game = config["games"]["val"][int(i >= 6)]
        sid = f"val/{game}/{game}_{i:04d}_0.png"
        quads = [[x, 0, x + 8, 0, x + 8, 4, x, 4] for x in (0, 12, 24)[: 3 if i < 7 else 2]]
        objs = [
            SimpleNamespace(cls="logo", polygons=(q,), difficult=False, crowd=False) for q in quads
        ]
        detections = [("logo", 0.8, q) for q in quads[:-1]] + [("logo", 0.8, quads[0])]
        pairs.append(logo_obb._match(SimpleNamespace(id=sid, objects=objs), detections))
    matches, frames = map(list, zip(*pairs, strict=True))
    threshold = logo_obb._best_f1(matches)
    scores = logo_obb._summarize(matches, frames, threshold)
    by_game = {}
    for game in config["games"]["val"]:
        m, r = zip(*(p for p in pairs if logo_obb._game_id(p[1]["image"]) == game), strict=True)
        by_game[game] = logo_obb._summarize(m, r, threshold)
    keys = ("geometry", "dataset", "split_fp", "part", "params")
    extra = dict(
        selection="max(F1@0.50, threshold)",
        by_game=by_game,
        comparable=fingerprint_of([config[k] for k in keys]),
    )
    return scores, extra, frames


def _model(dataset, index):
    return f"{dataset}/train/20000101-000000-{index:04x}"


def _weight(index):
    return sha256(f"synthetic-{index}".encode()).hexdigest()


def _make(
    script, root, group="ratio4", seed=42, *, mirror=False, number=None, target=100, hit=None
):
    task = "board" if group in ALL_BOARD_GROUPS else "logo"
    version, stage, order = script.selector.DATA[task]
    dataset = version.partition("@")[0]
    dataset_fp, split_fp = script.FINGERPRINTS[task]
    index = order.index(group) * 3 + SEEDS.index(seed) if number is None else number
    ref = f"{dataset}/{stage}/20000101-010000-{index + 100 * mirror:04x}"
    model = _model(dataset, index)
    train = root / "runs" / model
    folder = root / "runs" / ref
    parent = None
    params = {}
    if group in PARENT_GROUPS:
        idx = order.index("union") * 3 + SEEDS.index(seed)
        parent = {"parent": _model(dataset, idx), "parent_sha256": _weight(idx)}
        params["parent_sha256"] = _weight(idx)
    ratio = {"ratio4": 4, "ratio2": 2, "boundary": 2}.get(group)
    cfg, recipe_fp = script.selector._recipe(group, seed, ratio, parent=parent)
    framework = cfg["framework"]
    trainer = cfg["trainer"]["name"]
    predictor = script.selector.TRAINERS.entry(trainer).meta["predictor"]
    if group in CONTEXT_GROUPS:
        conditions = context_conditions(group)
        if conditions["fusion"]:
            params["semantic_sha256"] = conditions["semantic_sha256"]
        arch = board_context.context_arch(conditions["phase"], conditions["fusion"])
    elif trainer == "ultralytics":
        arch = Path(cfg["trainer"]["params"]["model"]).stem
    else:
        arch = board_union.PHASE_ARCH if framework.get("phase") else board_union.ARCH
    source = dict(
        dataset=version,
        dataset_fp=dataset_fp,
        pretrained_sha256=script.selector.INITIAL[task],
        recipe_fp=recipe_fp,
        **params,
    )
    if not mirror:
        write_json(
            train / "run.json",
            _info(
                model,
                source,
                dict(arch=arch, trainer=trainer, tracking="finished"),
                mlflow_run=f"{index:032x}",
            ),
        )
        write_yaml(train / "config.yaml", cfg)
    inputs = dict(
        dataset=version,
        dataset_fp=dataset_fp,
        split_fp=split_fp,
        model=model,
        weights_sha256=_weight(index),
    )
    config = dict(
        **inputs,
        recipe_fp=recipe_fp,
        arch=arch,
        predictor=predictor,
        imgsz=framework["imgsz"],
        operator=">=",
        half=False,
        part="val",
        params=script.selector._validation_params(task, group),
    )
    if task == "board":
        inputs["raw_fp"] = fingerprint_of("synthetic input identity")
        config.update(
            schema=board_masks.SCHEMA,
            raw_fp=inputs["raw_fp"],
            training_commit=CODE["git_commit"],
            thresholds=[i / 20 for i in range(1, 20)],
            retina_masks=trainer == "ultralytics",
        )
        if mirror:
            config["params"]["hflip"] = True
        if hit is None:
            hit = {"ratio4": 60, "ratio2": 65, "boundary": 67, "union": 85}.get(group, 50)
            hit += (0, 1, 5)[SEEDS.index(seed)] + int(mirror) * 2
        scores, extra, frames = _board(config, hit, target)
    else:
        config.update(
            task="obb",
            simulated=False,
            geometry=logo_obb.GEOMETRY,
            games={"val": ["12094", "156661"]},
            iou_thresholds=list(IOU_THRESHOLDS),
        )
        scores, extra, frames = _logo(config)
    inputs["comparable"] = extra["comparable"]
    write_yaml(folder / "config.yaml", config)
    write_jsonl(folder / "predictions.jsonl", frames)
    report = dict(
        **config,
        **scores,
        **extra,
        ref=ref,
        thresholds_from=ref,
        device="cuda:0",
        predictions_sha256=hash_file(folder / "predictions.jsonl"),
    )
    write_json(folder / "metrics.json", report)
    summary = dict(**scores, part="val", metrics_sha256=hash_file(folder / "metrics.json"))
    write_json(folder / "run.json", _info(ref, inputs, summary))
    return ref


def _sample(script, root, groups, *, task="board"):
    return {
        "task": task,
        "groups": {g: [_make(script, root, g, s) for s in reversed(SEEDS)] for g in groups},
    }


def test_incomplete_cli_preserves_all_seed_evidence_and_only_averages_complete_groups(
    script, workspace
):
    manifest = _sample(script, workspace, ("ratio4", "ratio2", "union_edge"))
    manifest["groups"]["boundary"] = [_make(script, workspace, "boundary", 137)]
    manifest["groups"]["union"] = []
    source = workspace / "manifest.yaml"
    target = workspace / "paper"
    write_yaml(source, manifest)
    invocation = CliRunner().invoke(script.main, [str(source), "--target", str(target)])
    assert invocation.exit_code == 0, invocation.output
    assert "未齐" in invocation.output
    index = read_json(target / "manifest.json")
    assert index["complete"] is False and len(index["sha256"]) == 5
    for name, digest in index["sha256"].items():
        assert hash_file(target / name) == digest
    check = {r["group"]: r for r in _table(target, "groups")}
    assert list(check) == list(ALL_BOARD_GROUPS)
    assert check["boundary"]["dataset_fp"] == script.FINGERPRINTS["board"][0]
    assert not check["fullhd"]["dataset_fp"]
    assert (
        check["boundary"]["missing_seeds"] == "42,2026" and check["boundary"]["status"] == "partial"
    )
    assert check["boundary"]["primary_mean"] == check["union"]["primary_sd"] == ""
    assert check["union"]["status"] == "pending" and check["fullhd"]["status"] == "absent"
    assert (
        check["union_edge"]["passed"] == "False"
        and "primary_gain" in check["union_edge"]["failed_checks"]
    )
    assert check["ratio4"]["baseline"] == "ratio2" and check["ratio4"]["passed"] == ""
    values = [n / 103 for n in (60, 61, 65)]
    assert float(check["ratio4"]["primary_mean"]) == pytest.approx(mean(values))
    assert float(check["ratio4"]["primary_sd"]) == pytest.approx(stdev(values))
    assert float(check["ratio4"]["primary_delta"]) == pytest.approx(-5 / 103)
    seeds = _table(target, "seeds")
    assert len(seeds) == 10 and [int(r["seed"]) for r in seeds[:3]] == list(SEEDS)
    assert seeds[0]["calibration"] == manifest["groups"]["ratio4"][-1]
    assert seeds[0]["threshold"] == "0.95" and seeds[0]["fp"] == "300"
    assert len(_table(target, "failures")) == 1000
    scenes = _table(target, "scenes")
    assert len(scenes) == 6 and {r["images"] for r in scenes} == {"44", "56"}
    assert (target / "groups.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    page = (target / "report.md").read_text(encoding="utf-8")
    assert "种子 42" in page and "种子 2026" in page and f"{60 / 103:.5f}" in page
    assert "valid/000.png" in page and "42,2026" in page and "未通过" in page
    with pytest.raises(ConfigError, match=r"boundary \[42,2026\]"):
        script.run(manifest, workspace / "strict", require_complete=True)
    assert not (workspace / "strict").exists()


@pytest.mark.parametrize("task", ["board", "logo"])
def test_empty_index_is_a_status_report_and_has_csv_headers(script, workspace, task):
    target = workspace / "partial"
    result = script.run({"task": task, "groups": {}}, target)
    assert result["complete"] is False
    assert all(r["status"] == "absent" for r in _table(target, "groups"))
    assert _table(target, "seeds") == _table(target, "failures") == _table(target, "scenes") == []
    assert (target / "failures.csv").read_text(encoding="utf-8-sig").endswith("image,tp,fp,fn\n")


def test_full_board_and_hflip_are_separate_without_freeze(script, workspace):
    data = _sample(script, workspace, ALL_BOARD_GROUPS)
    out = workspace / "without-flip"
    assert script.run(data, out)["complete"] is False
    assert _table(out, "groups")[-1]["group"] == "hflip"
    assert _table(out, "groups")[-1]["status"] == "absent"
    data["hflip"] = [_make(script, workspace, "union", s, mirror=True) for s in SEEDS]
    ready = workspace / "with-flip"
    assert script.run(data, ready, require_complete=True)["complete"] is True
    seeds = _table(ready, "seeds")
    assert len(seeds) == 63 and len({s["model"] for s in seeds}) == 60
    assert {r["group"] for r in seeds} == set(ALL_BOARD_GROUPS) | {"hflip"}
    check = {r["group"]: r for r in _table(ready, "groups")}
    for name in ("tune", "fusion", "light", "fullhd", "hflip"):
        assert check[name]["baseline"] == "union"
    assert check["hflip"]["passed"] == "True"
    assert float(check["hflip"]["primary_delta"]) == pytest.approx(2 / 103)
    assert not (workspace / "docs/soccernet-choice.json").exists()
    data["hflip"] = [_make(script, workspace, "union_edge", 42, mirror=True)]
    with pytest.raises(ConfigError, match="镜像"):
        script.run(data, workspace / "wrong-pair")


def test_full_logo_replays_matching_including_per_match_failures(script, workspace):
    data = _sample(script, workspace, ALL_LOGO_GROUPS, task="logo")
    target = workspace / "logo"
    assert script.run(data, target, require_complete=True)["complete"] is True
    seeds = _table(target, "seeds")
    assert len(seeds) == 33 and seeds[0]["primary_metric"] == "AP50-95"
    assert seeds[0]["secondary_metric"] == "AP50"
    assert {r["geometry"] for r in seeds} == {logo_obb.GEOMETRY}
    assert {r["tp"] for r in seeds} == {"20"}
    assert len(_table(target, "failures")) == 33 * 13
    scenes = _table(target, "scenes")
    assert len(scenes) == 22 and {r["scene"] for r in scenes} == {"12094", "156661"}
    assert {r["images"] for r in scenes} == {"6", "7"}
    assert {float(r["fp_mean"]) for r in scenes} == {6.0, 7.0}
    assert all(float(r["primary_sd"]) == 0 for r in scenes)
    assert {r["baseline"] for r in _table(target, "groups")} == {"default"}


def _mutate(folder, kind, key, value):
    path = folder / kind
    obj = read_yaml(path) if kind.endswith("yaml") else read_json(path)
    current = obj
    fields = key.split(".")
    for field in fields[:-1]:
        current = current[field]
    current[fields[-1]] = value
    if kind.endswith("yaml"):
        write_yaml(path, obj)
    else:
        write_json(path, obj)
    if kind == "metrics.json":
        _mutate(folder, "run.json", "summary.metrics_sha256", hash_file(path))


@pytest.mark.parametrize(
    ("file", "key", "value"),
    [
        ("config.yaml", "params.imgsz", 640),
        ("config.yaml", "half", True),
        ("config.yaml", "operator", ">"),
        ("config.yaml", "params.conf", 0.5),
        ("config.yaml", "params.max_det", 999),
        ("config.yaml", "retina_masks", False),
        ("metrics.json", "simulated", True),
        ("metrics.json", "geometry", "bbox"),
        ("metrics.json", "task", "detect"),
        ("metrics.json", "selection", "frozen"),
        ("metrics.json", "thresholds_from", "other"),
        ("metrics.json", "threshold", 0.5),
        ("metrics.json", "global_iou", 0.91),
        ("metrics.json", "scenes.board+occlusion.images", 1),
        ("metrics.json", "device", "cpu"),
        ("metrics.json", "masks_fp", "not-a-fingerprint"),
        ("metrics.json", "predictions_sha256", "5" * 64),
        ("metrics.json", "comparable", fingerprint_of("fake")),
        ("metrics.json", "weights_sha256", "9" * 64),
        ("metrics.json", "dataset_fp", fingerprint_of("different")),
        ("metrics.json", "split_fp", fingerprint_of("different")),
        ("metrics.json", "training_commit", "7654321"),
        ("metrics.json", "arch", "another"),
        ("metrics.json", "predictor", "demo"),
        ("run.json", "status", "failed"),
        ("run.json", "summary.part", "test"),
        ("run.json", "summary.global_iou", 0.1),
        ("run.json", "summary.metrics_sha256", "0" * 64),
        ("run.json", "inputs.comparable", fingerprint_of("another")),
        ("run.json", "inputs.dataset", "football-board-sn@latest"),
        ("run.json", "inputs.model", "football-board-sn/train/20000101-020202-ffff"),
        ("run.json", "code.dirty", True),
        ("run.json", "code.lock", "sha256:" + "7" * 64),
        ("train/config.yaml", "framework.seed", 42.0),
        ("train/config.yaml", "framework.seed", 46),
        ("train/config.yaml", "framework.mask_ratio", 2),
        ("train/config.yaml", "framework.epochs", 1),
        ("train/config.yaml", "trainer.name", "demo"),
        ("train/config.yaml", "trainer.params.model", "other.pt"),
        ("train/run.json", "status", "failed"),
        ("train/run.json", "inputs.pretrained_sha256", "b" * 64),
        ("train/run.json", "inputs.recipe_fp", fingerprint_of("wrong")),
        ("train/run.json", "summary.tracking", "failed"),
        ("train/run.json", "code.dirty", True),
        ("train/run.json", "mlflow_run", None),
    ],
)
def test_archive_drift_never_publishes_even_one_seed(script, workspace, file, key, value):
    ref = _make(script, workspace)
    folder = workspace / "runs" / ref
    if file.startswith("train/"):
        folder = workspace / "runs" / read_json(folder / "run.json")["inputs"]["model"]
    _mutate(folder, file.split("/")[-1], key, value)
    with pytest.raises(ConfigError, match="无法核对归档"):
        script.run({"task": "board", "groups": {"ratio4": [ref]}}, workspace / "bad")
    assert not (workspace / "bad").exists()


@pytest.mark.parametrize(
    ("file", "key", "value"),
    [
        ("config.yaml", "iou_thresholds", [0.5]),
        ("config.yaml", "games.val", ["12094"]),
        ("config.yaml", "geometry", "xyxy"),
        ("metrics.json", "by_game.12094.tp", 0),
        ("metrics.json", "AP50-95", 0.1234),
        ("metrics.json", "threshold", 0.5),
        ("train/config.yaml", "framework.degrees", 20.0),
        ("train/config.yaml", "framework.nbs", 8),
        ("train/config.yaml", "framework.split", "test"),
        ("train/config.yaml", "framework.fraction", 0.5),
        ("train/config.yaml", "framework.mosaic", 0.0),
        ("train/config.yaml", "trainer.params.logo_prototype", True),
    ],
)
def test_logo_drift_rejected(script, workspace, file, key, value):
    ref = _make(script, workspace, "default")
    folder = workspace / "runs" / ref
    if file.startswith("train/"):
        folder = workspace / "runs" / read_json(folder / "run.json")["inputs"]["model"]
    _mutate(folder, file.split("/")[-1], key, value)
    with pytest.raises(ConfigError):
        script.run({"task": "logo", "groups": {"default": [ref]}}, workspace / "bad")


@pytest.mark.parametrize(
    "case",
    ["duplicate", "image", "target", "union", "iou", "scene", "row-count", "quad", "tp", "fp"],
)
def test_inconsistent_jsonl_fails_with_recomputed_file_hashes(script, workspace, case):
    logo = case in {"quad", "tp", "fp"}
    group = "default" if logo else "ratio4"
    ref = _make(script, workspace, group)
    folder = workspace / "runs" / ref
    path = folder / "predictions.jsonl"
    frames = read_jsonl(path)
    if case == "duplicate":
        frames[0] = frames[1]
    elif case == "image":
        frames[0]["image"] = "test/001.png"
    elif case == "target":
        frames[0]["target_pixels"] = 0
    elif case == "scene":
        frames[0]["scene"] = "other"
    elif case == "row-count":
        frames.pop()
    elif case == "quad":
        frames[0]["ground_truth"][0]["quad"] = [0, 0, 8, 4]
    else:
        frames[0][case] = 0
    write_jsonl(path, frames)
    _mutate(folder, "metrics.json", "predictions_sha256", hash_file(path))
    with pytest.raises(ConfigError):
        script.run(
            {"task": "logo" if logo else "board", "groups": {group: [ref]}}, workspace / "bad"
        )


@pytest.mark.parametrize(
    "issue", ["duplicate", "truth", "raw", "config", "lock", "weights", "tracking"]
)
def test_drift_across_otherwise_self_consistent_archives(script, workspace, issue):
    a = _make(script, workspace)
    b = _make(
        script,
        workspace,
        seed=42 if issue == "duplicate" else 137,
        number=99,
        target=101 if issue == "truth" else 100,
    )
    fb = workspace / "runs" / b
    tb = workspace / "runs" / read_json(fb / "run.json")["inputs"]["model"]
    if issue == "config":
        _mutate(tb, "config.yaml", "framework.other_default", True)
    elif issue == "lock":
        for f in (fb, tb):
            _mutate(f, "run.json", "code.lock", "sha256:" + "2" * 64)
    elif issue == "tracking":
        _mutate(tb, "run.json", "mlflow_run", "0" * 32)
    elif issue in {"weights", "raw"}:
        key, value = (
            ("weights_sha256", _weight(0))
            if issue == "weights"
            else ("raw_fp", fingerprint_of("changed"))
        )
        _mutate(fb, "run.json", "inputs." + key, value)
        _mutate(fb, "config.yaml", key, value)
        _mutate(fb, "metrics.json", key, value)
    with pytest.raises(ConfigError, match=r"不一致|重复"):
        script.run({"task": "board", "groups": {"ratio4": [a, b]}}, workspace / "bad")


def test_no_incomplete_baseline_carries_into_later_stages(script, workspace):
    data = _sample(script, workspace, ("ratio4", "union", "tune", "fusion"))
    script.run(data, workspace / "out")
    groups = {r["group"]: r for r in _table(workspace / "out", "groups")}
    for name in data["groups"]:
        assert groups[name]["status"] == "complete" and groups[name]["primary_mean"]
        assert not groups[name]["baseline"] and not groups[name]["primary_delta"]


def test_cross_seed_parent_binding_rejected(script, workspace):
    data = _sample(script, workspace, ("union", "tune"))
    parent = workspace / "runs" / data["groups"]["union"][0]
    child = workspace / "runs" / data["groups"]["tune"][-1]
    other = read_json(parent / "run.json")["inputs"]
    train = workspace / "runs" / read_json(child / "run.json")["inputs"]["model"]
    _mutate(train, "config.yaml", "trainer.params.parent", other["model"])
    _mutate(train, "config.yaml", "trainer.params.parent_sha256", other["weights_sha256"])
    _mutate(train, "run.json", "inputs.parent_sha256", other["weights_sha256"])
    with pytest.raises(ConfigError, match="同种子"):
        script.run(data, workspace / "out")


@pytest.mark.parametrize(
    "kind", ["extra", "unknown", "duplicate", "badref", "train", "wrong", "many", "malformed"]
)
def test_manifest_rejected_before_reading_archives(script, workspace, monkeypatch, kind):
    ref = "football-board-sn/mask-eval/20000101-010000-ab12"
    data = {"task": "board", "groups": {"ratio4": [ref]}}
    if kind == "extra":
        data["ignore"] = True
    elif kind == "unknown":
        data["groups"]["extra"] = []
    elif kind == "duplicate":
        data["groups"]["ratio2"] = [ref]
    elif kind == "badref":
        data["groups"]["union"] = ["../x"]
    elif kind == "train":
        data["groups"]["union"] = [ref.replace("mask-eval", "train")]
    elif kind == "wrong":
        data["task"] = "logo"
    elif kind == "many":
        data["groups"]["union"] = [ref] * 4
    else:
        data["groups"]["boundary"] = None
    monkeypatch.setattr(script, "_archive", lambda *a, **k: pytest.fail("不能访问归档"))
    with pytest.raises(ConfigError):
        script.run(data, workspace / "out")


@pytest.mark.parametrize("part", ["train", "test", "other"])
def test_split_rejected_after_only_metadata(script, workspace, monkeypatch, part):
    ref = "football-board-sn/mask-eval/20000101-010000-ab12"
    write_yaml(workspace / "runs" / ref / "config.yaml", {"part": part})
    monkeypatch.setattr(script, "_metadata", lambda *a, **k: pytest.fail("非验证引用不得继续"))
    with pytest.raises(ConfigError, match="验证归档"):
        script.run({"task": "board", "groups": {"ratio4": [ref]}}, workspace / "bad")


def test_legacy_requires_preexisting_external_digest(script, workspace, monkeypatch):
    ref = _make(script, workspace)
    f = workspace / "runs" / ref
    report = read_json(f / "metrics.json")
    external = {k: report.pop(k) for k in ("predictions_sha256", "masks_fp")}
    write_json(f / "metrics.json", report)
    _mutate(f, "run.json", "summary.metrics_sha256", hash_file(f / "metrics.json"))
    data = {"task": "board", "groups": {"ratio4": [ref]}}
    with pytest.raises(ConfigError):
        script.run(data, workspace / "unknown")
    monkeypatch.setattr(script.selector, "LEGACY", {ref: external})
    script.run(data, workspace / "known")
    assert _table(workspace / "known", "seeds")[0]["masks_fp"] == external["masks_fp"]
    external["predictions_sha256"] = "0" * 64
    with pytest.raises(ConfigError):
        script.run(data, workspace / "wrong")


def test_archive_reads_are_bounded_and_output_is_reproducible(script, workspace, monkeypatch):
    manifest = _sample(script, workspace, ("union",))
    baseline = workspace / "one"
    again = workspace / "two"
    allowed = set()
    for ref in manifest["groups"]["union"]:
        folder = workspace / "runs" / ref
        train = workspace / "runs" / read_json(folder / "run.json")["inputs"]["model"]
        allowed.update(
            folder / name
            for name in ("run.json", "metrics.json", "config.yaml", "predictions.jsonl")
        )
        allowed.update(train / name for name in ("run.json", "config.yaml"))
    original = Path.open

    def restricted(path, *args, **kwargs):
        if path.is_relative_to(workspace / "runs"):
            assert path in allowed and not set(str(args[:1])) & set("wx+")
        assert not any(path.is_relative_to(workspace / key) for key in ("mlflow", "data", "models"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", restricted)
    monkeypatch.setattr(
        script.selector, "verify_training", lambda *a, **k: pytest.fail("禁止训练深验")
    )
    monkeypatch.setattr(
        script.selector, "verify_evaluation", lambda *a, **k: pytest.fail("禁止读取发布树")
    )
    script.run(manifest, baseline)
    script.run(manifest, again)
    assert {p.name: p.read_bytes() for p in baseline.iterdir()} == {
        p.name: p.read_bytes() for p in again.iterdir()
    }
    with pytest.raises(ConfigError, match="存在"):
        script.run(manifest, baseline)
    assert (baseline / "report.md").read_bytes() == (again / "report.md").read_bytes()


@pytest.mark.parametrize(
    "area", ["runs", "models/pretrained", "data/raw", "data/processed", "mlflow", "configs"]
)
def test_target_cannot_modify_project_inputs(script, workspace, area):
    with pytest.raises(ConfigError, match="工作区"):
        script.run({"task": "logo", "groups": {}}, workspace / area / "bad-output")


def test_export_failure_does_not_leave_a_partial_report(script, workspace, monkeypatch):
    def stop(report, folder, **kwargs):
        (folder / "partial").touch()
        raise OSError("synthetic interruption")

    monkeypatch.setattr(script.football_ablation, "export", stop)
    with pytest.raises(OSError, match="synthetic interruption"):
        script.run({"task": "board", "groups": {}}, workspace / "out")
    assert not (workspace / "out").exists()

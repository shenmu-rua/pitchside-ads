"""足球实验目录回归。仅合成档案，无训练、无真实数据、无网络和进程控制。"""

from __future__ import annotations

import hashlib
import json
import statistics

import pytest

from pitchside_ads.common import paths
from pitchside_ads.common.errors import ConfigError, RunNotFoundError
from pitchside_ads.common.fileio import read_json, write_json, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file, short_id
from pitchside_ads.data.core.fingerprints import processed_fingerprint
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.football import experiment_records as source
from pitchside_ads.football.experiment_records import BOARD, LOGO, SMOKE, Records
from pitchside_ads.football.experiments import FootballExperiments
from pitchside_ads.train.metrics import append_epoch
from pitchside_ads.train.recipe import parse_recipe

_PRIVATE = "internal-value-do-not-return"
_STAMP = "2026-12-20T07:05:00+08:00"
_SEEDS = (42, 137, 2026)


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path / "ws"
    monkeypatch.setenv(paths.ENV_HOME, str(path))
    paths.init_workspace(path)
    yield path
    paths.clear_cache()


def _safe(result):
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert _PRIVATE not in raw
    assert str(paths.get_workspace().name) + "/private" not in raw
    for hidden in (
        "secret-key",
        "https:",
        "C:/",
        "api_token",
        "models/pretrained",
        "/test/",
        "private-operator",
    ):
        assert hidden not in raw
    return result


def _meta(dataset=BOARD):
    task = source.TASKS[dataset]
    settings = {"task": task, "classes": ["board"] if task == "segment" else ["logo"]}
    raw = fingerprint_of([dataset, "raw"])
    processed = processed_fingerprint(raw, settings, 3)
    return {
        "dataset": dataset,
        "version": short_id(processed),
        "settings": settings,
        "pipeline_version": 3,
        "fingerprints": {
            "dataset": fingerprint_of([dataset]),
            "split": fingerprint_of([dataset, "split"]),
            "processed": processed,
            "quality": "a" * 64,
            "export": fingerprint_of([dataset, "export"]),
            "raw": raw,
        },
    }


def _install(dataset=BOARD, *, latest=False):
    meta = _meta(dataset)
    version = meta["version"]
    write_json(paths.processed_dir(dataset) / version / "dataset.json", meta)
    cfg = _config(dataset)
    if latest:
        cfg["dataset"] = dataset + "@latest"
    name = "football-demo" if dataset == SMOKE else dataset
    write_yaml(paths.recipe_path(name), cfg)
    if dataset != SMOKE:
        weight = paths.pretrained_dir() / cfg["trainer"]["params"]["model"]
        weight.write_bytes(b"synthetic-placeholder")
    return version


def _config(dataset=BOARD, *, seed=42, imgsz=960):
    demo = dataset == SMOKE
    model = "yolo11s-obb.pt" if source.TASKS[dataset] == "obb" else "yolo11s-seg.pt"
    framework = {"epochs": 5, "imgsz": imgsz, "batch": 4}
    if not demo:
        framework.update(seed=seed, deterministic=True)
    return {
        "dataset": dataset + "@" + _meta(dataset)["version"],
        "trainer": {"name": "demo", "params": {"seed": seed}}
        if demo
        else {"name": "ultralytics", "params": {"model": model}},
        "framework": framework,
        "tracking": {"mlflow": True, "experiment": dataset},
    }


def _new(dataset, stage, i, status="succeeded"):
    rid = f"20261220-070500-{i:04x}"
    ref = f"{dataset}/{stage}/{rid}"
    rec = {
        "run_id": rid,
        "dataset": dataset,
        "stage": stage,
        "ref": ref,
        "status": status,
        "started_at": _STAMP,
        "ended_at": None if status == "running" else _STAMP,
        "summary": {},
        "inputs": {},
        "code": {"git_commit": "abc4017", "dirty": False},
        "command": _PRIVATE + " --api_token=secret-key",
        "env": {"url": "https://private-operator"},
        "error": {"message": "C:/" + _PRIVATE},
        "overrides": [{"key": _PRIVATE}],
    }
    folder = paths.run_dir(stage, rid, dataset)
    folder.mkdir(parents=True)
    return folder, rec


def _train(i, dataset=BOARD, *, seed=42, imgsz=960, status="succeeded", epochs=3):
    folder, rec = _new(dataset, "train", i, status)
    ref = rec["ref"]
    cfg = _config(dataset, seed=seed, imgsz=imgsz)
    write_yaml(folder / "config.yaml", cfg)
    for j in range(1, epochs + 1):
        append_epoch(
            folder / "metrics.csv",
            {"epoch": j, "seg_loss": 1 / j, "mask_mAP50": 0.1 * j, "seconds": 12.5},
        )
    if status != "running":
        recipe = parse_recipe(_config(dataset), name=dataset, where="synthetic")
        rec["inputs"].update(
            dataset=cfg["dataset"],
            dataset_fp=_meta(dataset)["fingerprints"]["dataset"],
            recipe_fp=fingerprint_of(recipe.to_dict()),
            pretrained_sha256="1" * 64,
        )
    if status == "succeeded":
        trainer = cfg["trainer"]["name"]
        rec["summary"] = {
            "trainer": trainer,
            "tracking": "finished",
            "weights": "C:/" + _PRIVATE,
            "metrics": {"test_score": _PRIVATE},
        }
        card = {
            "ref": ref,
            "dataset": cfg["dataset"],
            "dataset_fp": rec["inputs"]["dataset_fp"],
            "task": source.TASKS[dataset],
            "classes": _meta(dataset)["settings"]["classes"],
            "imgsz": imgsz,
            "simulated": dataset == SMOKE,
            "predictor": source.PREDICTORS[trainer],
            "arch": "board-small",
            "display_name": _PRIVATE,
            "metrics": {"api_token": _PRIVATE},
            "weights": {"best": "C:/" + _PRIVATE, "md5": "0" * 32},
        }
        write_json(folder / "model.json", card)
    write_json(folder / "run.json", rec)
    return ref


def _folder(ref):
    return paths.runs_dir() / ref


def _rewrite(path, **changes):
    write_json(path, {**read_json(path), **changes})


def _validation(
    i, *, dataset=BOARD, seed=42, imgsz=960, score=0.8, secondary=0.9, part="val", split=None
):
    model = _train(i, dataset, seed=seed, imgsz=imgsz)
    folder, rec = _new(dataset, source.STAGES[dataset], i)
    ref = rec["ref"]
    train = read_json(_folder(model) / "run.json")
    split_fp = split or _meta(dataset)["fingerprints"]["split"]
    params = {"device": "cpu", "imgsz": imgsz}
    shared = {
        "dataset": train["inputs"]["dataset"],
        "dataset_fp": train["inputs"]["dataset_fp"],
        "split_fp": split_fp,
        "model": model,
        "weights_sha256": hashlib.sha256(model.encode()).hexdigest(),
    }
    record = {
        "ref": ref,
        "part": part,
        "task": source.TASKS[dataset],
        "simulated": False,
        "operator": ">=",
        "half": False,
        "recipe_fp": train["inputs"]["recipe_fp"],
        "thresholds_from": ref,
        "arch": "board-small",
        "imgsz": imgsz,
        "predictor": "ultralytics",
        "params": params,
        "predictions_sha256": "9" * 64,
        "threshold": 0.5,
        "images": 12,
        "details": "C:/" + _PRIVATE,
    }
    scores = {"threshold": 0.5, "images": 12}
    if dataset == BOARD:
        grid = [0.2, 0.5]
        shared["raw_fp"] = _meta(dataset)["fingerprints"]["raw"]
        protocol = {
            "schema": board_masks.SCHEMA,
            "part": part,
            "dataset": shared["dataset"],
            "split_fp": split_fp,
            "params": params,
            "thresholds": grid,
        }
        scores.update(global_iou=score, mean_positive_iou=secondary, positive_images=11)
        record.update(
            geometry="visible_board_mask_union",
            selection="max(global_iou, threshold)",
            training_commit=train["code"]["git_commit"],
            thresholds=grid,
            sweep=[{**scores, "global_iou": 0.01, "threshold": 0.2}, dict(scores)],
        )
    else:
        protocol = [logo_obb.GEOMETRY, shared["dataset"], split_fp, part, params]
        scores.update({"AP50": secondary, "AP50-95": score, "tp": 3})
        record.update(
            geometry=logo_obb.GEOMETRY,
            selection="max(F1@0.50, threshold)",
            iou_thresholds=list(logo_obb.IOU_THRESHOLDS),
            games={"test": [_PRIVATE]},
        )
    shared["comparable"] = fingerprint_of(protocol)
    rec["inputs"] = shared
    write_json(folder / "metrics.json", {**record, **shared, **scores})
    rec["summary"] = {**scores, "metrics_sha256": hash_file(folder / "metrics.json"), "part": part}
    write_json(folder / "run.json", rec)
    return ref


def test_isolated_catalog_does_not_modify_files_or_read_other_datasets(root, monkeypatch):
    _install(BOARD)
    _install(SMOKE, latest=True)
    ref = _validation(1)
    _validation(2, dataset=LOGO)
    demo = _train(3, SMOKE)
    _new("football-board-sn-bak", "train", 4)
    _new("helmet", "train", 5)
    before = {p: hash_file(p) for p in root.rglob("*") if p.is_file()}
    visited = []
    actual = Records.read

    def verify(self, path, *args):
        visited.append(path)
        assert path.suffix in {".json", ".csv", ".yaml"}
        return actual(self, path, *args)

    monkeypatch.setattr(Records, "read", verify)
    service = FootballExperiments()
    real = _safe(service.catalog(dataset=BOARD))
    assert visited and all(
        BOARD in str(p) and SMOKE not in str(p) and LOGO not in str(p) for p in visited
    )
    assert real["datasets"] == [BOARD] and len(real["runs"]) == len(real["validations"]) == 1
    assert real["validations"][0]["ref"] == ref and real["validations"][0]["part"] == "val"
    row = real["runs"][0]
    assert row["recipe"] == BOARD and row["status"] == "succeeded" and row["epoch"] == 3
    assert row["metrics"]["mask_mAP50"] == 0.3 and row["seed"] == 42 and row["simulated"] is False
    assert real["versions"][0]["version"] == _meta()["version"]
    visited.clear()
    fake = _safe(service.catalog(simulated=True))
    assert (
        fake["runs"][0]["ref"] == demo and fake["runs"][0]["simulated"] and not fake["validations"]
    )
    assert all(SMOKE in str(p) or "football-demo" in str(p) for p in visited)
    assert before == {p: hash_file(p) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "options",
    [
        {"dataset": "helmet"},
        {"dataset": "football-board-sn-bak"},
        {"dataset": "../football-board"},
        {"dataset": SMOKE},
        {"dataset": BOARD, "simulated": True},
        {"simulated": "false"},
        {"simulated": 1},
        {"limit": 0},
        {"limit": 101},
        {"limit": False},
        {"dataset": {}},
    ],
)
def test_invalid_catalog_input_never_opens_a_record(root, monkeypatch, options):
    monkeypatch.setattr(Records, "read", lambda *_: pytest.fail("unexpected read"))
    with pytest.raises(ConfigError):
        FootballExperiments().catalog(**options)


@pytest.mark.parametrize("status", ["running", "succeeded", "interrupted", "failed"])
def test_curve_preserves_state_and_uses_complete_training_metrics_only(root, status):
    svc = FootballExperiments()
    ref = _train(1, status=status)
    if status == "running":
        with (_folder(ref) / "metrics.csv").open("ab") as f:
            f.write(b"4,0.")
    value = _safe(svc.curve(ref, limit=2))
    assert value["run"]["status"] == status and value["truncated"]
    assert [p["epoch"] for p in value["points"]] == [2, 3]
    assert value["points"][0]["seg_loss"] == 0.5
    assert "global_iou" not in value["points"][0]
    early = svc.curve(_train(2, status="running", epochs=0))
    assert early["points"] == [] and early["run"]["epoch"] is None


@pytest.mark.parametrize(
    "content",
    [
        "epoch,seg_loss\n1,nan\n",
        "epoch,mask_mAP50\n1,1.5\n",
        "epoch,lr\n1,0.1\n1,0.01\n",
        "epoch,lr\n2,0.1\n",
        "epoch,lr,lr\n1,2,3\n",
        "epoch,test_AP\n1,1\n",
        "epoch,lr\n1,0.1",
        "epoch,seconds\n1,inf\n",
        "epoch,seg_loss\n1,=HYPERLINK(1)\n",
    ],
)
def test_malformed_or_injected_curves_never_escape(root, content):
    ref = _train(1)
    (_folder(ref) / "metrics.csv").write_text(content, encoding="utf8")
    with pytest.raises(RunNotFoundError):
        FootballExperiments().curve(ref)


@pytest.mark.parametrize("dataset", [BOARD, LOGO])
def test_validation_summary_paired_by_recorded_seed_not_position(root, dataset):
    baseline = [
        _validation(i, dataset=dataset, seed=s, score=v)
        for i, (s, v) in enumerate(zip(_SEEDS, [0.60, 0.72, 0.63], strict=True))
    ]
    candidate = [
        _validation(i + 10, dataset=dataset, seed=s, score=v, imgsz=1536)
        for i, (s, v) in enumerate(zip(_SEEDS, [0.65, 0.70, 0.72], strict=True))
    ]
    svc = FootballExperiments()
    report = _safe(svc.compare(baseline, candidate[::-1]))
    assert report["seeds"] == list(_SEEDS) and report["missing_seeds"] == []
    assert report["metric"] == ("global_iou" if dataset == BOARD else "AP50-95")
    assert report["secondary_metric"] == ("mean_positive_iou" if dataset == BOARD else "AP50")
    assert report["primary"]["baseline"]["mean"] == 0.65
    assert report["primary"]["delta"]["mean"] == 0.04
    assert report["primary"]["delta"]["stdev"] == pytest.approx(
        statistics.stdev([0.05, -0.02, 0.09])
    )
    assert report["primary"]["improved"] == 2 and report["secondary"]["delta"]["mean"] == 0
    assert [p["delta"] for p in report["pairs"]] == [0.05, -0.02, 0.09]
    assert "推理参数不同" in str(report["limitations"])
    single = _safe(svc.compare(baseline[:1], candidate[:1]))
    assert single["missing_seeds"] == [137, 2026] and single["primary"]["baseline"]["stdev"] is None
    assert single["primary"]["delta"]["stdev"] is None


@pytest.mark.parametrize(
    "change", ["duplicate", "seed", "group", "shared", "split", "task", "count"]
)
def test_incomparable_records_rejected(root, change):
    left = [_validation(1), _validation(2, seed=137)]
    right = [
        _validation(3),
        _validation(
            4,
            seed={"duplicate": 42, "seed": 2026}.get(change, 137),
            imgsz=1536 if change == "group" else 960,
            split=fingerprint_of("alternative") if change == "split" else None,
            dataset=LOGO if change == "task" else BOARD,
        ),
    ]
    if change == "shared":
        right[1] = left[1]
    if change == "count":
        right.pop()
    with pytest.raises(ConfigError):
        FootballExperiments().compare(left, right)


@pytest.mark.parametrize("change", ["test", "invalid", "no-part", "calibration"])
def test_holdout_headers_never_open_metrics_or_model(root, monkeypatch, change):
    ref = _validation(1, part="test" if change == "test" else "val")
    folder = _folder(ref)
    path = folder / "run.json"
    info = read_json(path)
    if change == "invalid":
        info["status"] = "interrupted"
    elif change == "no-part":
        del info["summary"]["part"]
    elif change == "calibration":
        info["inputs"]["calibration"] = ref
    write_json(path, info)
    visited = []
    actual = Records.read

    def observe(self, path, *args):
        visited.append(path)
        return actual(self, path, *args)

    monkeypatch.setattr(Records, "read", observe)
    svc = FootballExperiments()
    with pytest.raises(RunNotFoundError):
        svc.compare([ref], [ref])
    assert visited == [path]
    assert not _safe(svc.catalog())["validations"]
    assert folder / "metrics.json" not in visited


@pytest.mark.parametrize(
    "change",
    [
        "model",
        "simulated",
        "wrong-hash",
        "test",
        "threshold",
        "sweep",
        "scores",
        "geometry",
        "predictor",
        "split",
        "recipe",
        "grid",
        "part",
        "commit",
    ],
)
def test_mismatched_archive_cannot_be_compared_even_if_rehashed(root, change):
    ref = _validation(1)
    folder = _folder(ref)
    path = folder / "metrics.json"
    record = read_json(path)
    updates = {
        "model": {"model": _train(7)},
        "simulated": {"simulated": True},
        "wrong-hash": {"other": _PRIVATE},
        "test": {"part": "test"},
        "threshold": {"thresholds_from": "foreign"},
        "sweep": {"sweep": list(reversed(record["sweep"]))},
        "scores": {"global_iou": 0.99},
        "geometry": {"geometry": "horizontal-box"},
        "predictor": {"predictor": "demo"},
        "split": {"split_fp": fingerprint_of("other")},
        "recipe": {"recipe_fp": fingerprint_of("other")},
        "grid": {"thresholds": [0.5]},
        "part": {"part": "training"},
        "commit": {"training_commit": "badc0de"},
    }
    _rewrite(path, **updates[change])
    if change != "wrong-hash":
        info = read_json(folder / "run.json")
        info["summary"]["metrics_sha256"] = hash_file(path)
        write_json(folder / "run.json", info)
    with pytest.raises(RunNotFoundError):
        FootballExperiments().compare([ref], [ref])
    assert not _safe(FootballExperiments().catalog())["validations"]


@pytest.mark.parametrize(
    "change",
    [
        "missing-flag",
        "demo",
        "task",
        "dataset",
        "fp",
        "summary",
        "status",
        "ref",
        "untrusted-commit",
    ],
)
def test_simulated_or_inconsistent_model_is_not_a_real_result(root, change):
    ref = _train(1)
    folder = _folder(ref)
    card = read_json(folder / "model.json")
    info = read_json(folder / "run.json")
    match change:
        case "missing-flag":
            del card["simulated"]
        case "demo":
            card["predictor"] = "demo"
        case "task":
            card["task"] = "obb"
        case "dataset":
            card["dataset"] = SMOKE + "@aabbccddeeff"
        case "fp":
            card["dataset_fp"] = fingerprint_of("foreign")
        case "summary":
            info["summary"]["simulated"] = True
        case "status":
            info["status"] = _PRIVATE
        case "ref":
            info["ref"] = ref.replace(BOARD, LOGO)
        case "untrusted-commit":
            info["code"]["git_commit"] = _PRIVATE
    write_json(folder / "model.json", card)
    write_json(folder / "run.json", info)
    svc = FootballExperiments()
    if change == "untrusted-commit":
        assert _safe(svc.curve(ref))["run"]["commit"] is None
        return
    assert not _safe(svc.catalog())["runs"]
    with pytest.raises(RunNotFoundError):
        svc.curve(ref)


@pytest.mark.parametrize(
    "ref",
    [
        "",
        "../bad/train/20261201-123456-0000",
        r"C:\outside",
        None,
        {},
        SMOKE + "/train/20261220-070500-0001",
        BOARD + "/test/20261220-070500-0001",
        BOARD + "/train/20261220-070500-0001/..",
        "helmet/train/20261220-070500-0001",
        BOARD + "/train/２０２６１２２０-070500-0001",
    ],
)
def test_bad_references_fail_before_record_access(root, monkeypatch, ref):
    monkeypatch.setattr(Records, "read", lambda *_: pytest.fail("unexpected read"))
    with pytest.raises(RunNotFoundError) as err:
        FootballExperiments().curve(ref)
    assert err.value.__suppress_context__
    assert "outside" not in str(err.value)


def test_catalog_sorted_and_truncated_without_merging_types(root):
    for i in (3, 1, 2):
        _validation(i)
    service = FootballExperiments()
    result = service.catalog(limit=2)
    assert result["truncated"]
    for key in ("runs", "validations"):
        assert [r["ref"][-4:] for r in result[key]] == ["0003", "0002"]
    for limit in (0, True, 501):
        with pytest.raises(ConfigError):
            service.curve(result["runs"][0]["ref"], limit=limit)
    for invalid in ([], ["x"] * 9, "foo", [True], None):
        with pytest.raises(ConfigError):
            service.compare(invalid, invalid)


def test_workspace_must_stay_fixed(root, tmp_path, monkeypatch):
    svc = FootballExperiments()
    other = tmp_path / "other"
    paths.init_workspace(other)
    monkeypatch.setenv(paths.ENV_HOME, str(other))
    with pytest.raises(ConfigError):
        svc.catalog()


@pytest.mark.parametrize("dataset", [BOARD, LOGO, SMOKE, "football-board", "football-logo"])
def test_static_recipe_inspection_never_reads_export_or_weight_bytes(root, monkeypatch, dataset):
    demo = dataset == SMOKE
    latest = dataset in (SMOKE, "football-board", "football-logo")
    version = _install(dataset, latest=latest)
    original = Records.read

    def inspect(self, path, *args):
        assert path.name == "dataset.json" or path.parent == paths.recipe_path(dataset).parent
        return original(self, path, *args)

    monkeypatch.setattr(Records, "read", inspect)
    svc = FootballExperiments()
    name = "football-demo" if demo else dataset
    out = _safe(svc.check(name, simulated=demo, seed=137, version=version))
    assert out["ok"] is True and not out["problems"]
    assert out["recipe"]["seed"] == 137 and out["recipe"]["version"] == version
    assert out["recipe"]["split_fp"] == _meta(dataset)["fingerprints"]["split"]
    assert svc.check(name, simulated=demo)["ok"] is not latest
    assert not svc.check(name, simulated=demo, version="f" * 12)["ok"]
    assert not any(paths.runs_dir().iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        "no-recipe",
        "trainer",
        "missing",
        "bad-seed",
        "wrong-version",
        "weights",
        "foreign",
        "bad-task",
        "fp",
        "quality",
        "duplicate",
        "yaml-alias",
        "unknown-parameter",
    ],
)
def test_invalid_recipe_metadata_is_redacted_and_blocks_submission(root, bad):
    version = _install()
    file = paths.recipe_path(BOARD)
    cfg = _config()
    data = paths.processed_dir(BOARD) / version / "dataset.json"
    meta = read_json(data)
    match bad:
        case "no-recipe":
            file.rename(file.with_suffix(".bak"))
        case "duplicate":
            file.write_text(file.read_text(encoding="utf8") + "\ntrainer: demo\n", encoding="utf8")
        case "yaml-alias":
            file.write_text("trainer: &key [*key]\n", encoding="utf8")
        case "wrong-version":
            meta["version"] = "e" * 12
        case "weights":
            (paths.pretrained_dir() / "yolo11s-seg.pt").write_bytes(b"")
        case "missing":
            data.rename(data.with_suffix(".bak"))
        case "bad-task":
            meta["settings"]["task"] = "detect"
        case "fp":
            meta["settings"]["other"] = _PRIVATE
        case "quality":
            meta["fingerprints"]["quality"] = _PRIVATE
        case "trainer" | "foreign" | "bad-seed" | "unknown-parameter":
            if bad == "trainer":
                cfg["trainer"]["name"] = "demo"
            if bad == "foreign":
                cfg["dataset"] = _PRIVATE + "@" + version
            if bad == "bad-seed":
                cfg["framework"]["seed"] = True
            if bad == "unknown-parameter":
                cfg["trainer"]["params"]["bad_key"] = _PRIVATE
            write_yaml(file, cfg)
    if data.exists():
        write_json(data, meta)
    answer = _safe(FootballExperiments().check(BOARD))
    assert not answer["ok"] and answer["problems"]


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("football-demo", {}),
        (BOARD, {"simulated": True}),
        ("../../../training", {}),
        (BOARD, {"version": "latest"}),
        (BOARD, {"version": "abc123"}),
        (BOARD, {"seed": False}),
        (BOARD, {"seed": -1}),
        (BOARD, {"seed": 2**32}),
        (None, {}),
    ],
)
def test_static_check_rejects_unregistered_requests_before_reading(root, monkeypatch, name, kwargs):
    monkeypatch.setattr(Records, "read", lambda *_: pytest.fail("unexpected read"))
    with pytest.raises(ConfigError):
        FootballExperiments().check(name, **kwargs)


def test_record_budget_and_hard_links_fail_closed(root):
    ref = _train(1)
    path = _folder(ref) / "run.json"
    files = Records(root, budget=2)
    with pytest.raises(ValueError):
        files.read(path)
    assert files.truncated
    (root / "linked.json").hardlink_to(path)
    with pytest.raises(RunNotFoundError):
        FootballExperiments().curve(ref)


def test_huge_malformed_or_aliased_record_is_omitted(root):
    for i in range(3):
        ref = _train(i)
        path = _folder(ref) / "run.json"
        raw = path.read_text(encoding="utf8")
        if i == 0:
            path.write_text(raw + " " * 300000, encoding="utf8")
        elif i == 1:
            path.write_text('{"ref":"foreign",' + raw[1:], encoding="utf8")
        else:
            path.write_text('{"metric":NaN,' + raw[1:], encoding="utf8")
    assert not FootballExperiments().catalog()["runs"]


def test_fake_runs_cannot_be_fetched_as_real_with_a_direct_reference(root):
    ref = _train(1, SMOKE)
    svc = FootballExperiments()
    with pytest.raises(RunNotFoundError):
        svc.curve(ref)
    assert _safe(svc.curve(ref, simulated=True))["run"]["simulated"]
    with pytest.raises(RunNotFoundError):
        svc.compare([ref], [ref])


def test_offline_probe_is_independent_from_yolo_and_checks_its_own_model_card(root):
    _install()
    name = BOARD + "-probe"
    cfg = _config()
    cfg["trainer"] = {"name": "board-probe", "params": {"model": "dinov2-small.bin"}}
    write_yaml(paths.recipe_path(name), cfg)
    desk = FootballExperiments()
    assert not desk.check(name)["ok"]
    (paths.pretrained_dir() / "dinov2-small.bin").write_bytes(b"probe-file-state-only")
    assert desk.check(name)["ok"]
    rec = _train(85)
    folder = _folder(rec)
    write_yaml(folder / "config.yaml", cfg)
    run = read_json(folder / "run.json")
    run["summary"]["trainer"] = "board-probe"
    recipe = parse_recipe(cfg, name=name, where="test")
    run["inputs"]["recipe_fp"] = fingerprint_of(recipe.to_dict())
    write_json(folder / "run.json", run)
    assert not desk.catalog()["runs"]
    _rewrite(folder / "model.json", predictor="board-probe")
    assert desk.catalog()["runs"][0]["recipe"] == name
    assert desk.curve(rec)["run"]["trainer"] == "board-probe"
    cfg["trainer"]["params"]["model"] = "yolo11s-seg.pt"
    write_yaml(paths.recipe_path(name), cfg)
    assert not desk.check(name)["ok"]

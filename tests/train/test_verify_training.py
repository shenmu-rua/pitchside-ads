"""真实训练核验必须拒绝模拟、缺失、重复和错位的指标。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

from pitchside_ads.common.fileio import append_csv_row
from pitchside_ads.train.metrics import append_epoch
from pitchside_ads.train.trainers.yolo import METRIC_KEYS

audit = run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "verify_training.py"))


@pytest.mark.parametrize("cli", ["pitchside", "previous"])
def test_tracking_requires_consistent_tag_namespace(cli):
    info = {
        "ref": "demo/train/example",
        "command": f"{cli} train run demo",
        "env": {"python": "3.12", **({"pitchside_ads": "0.9"} if cli == "pitchside" else {})},
        "mlflow_run": "run1",
        "inputs": {"dataset_fp": "abc"},
        "code": {},
    }
    tags = {f"{cli}.{k}": info[k] for k in ("ref", "command")}
    tags[f"{cli}.dataset_fp"] = "abc"
    remote = SimpleNamespace(
        info=SimpleNamespace(run_id="run1", status="FINISHED", experiment_id="1"),
        data=SimpleNamespace(tags=tags, params={"tracking.experiment": "demo"}),
    )
    client = SimpleNamespace(
        get_run=lambda _: remote, get_experiment=lambda _: SimpleNamespace(name="demo")
    )
    config = {"tracking": {"experiment": "demo"}}
    assert audit["_check_tracking"](info, config, client) is remote
    tags["unrelated.dataset_fp"] = tags.pop(f"{cli}.dataset_fp")
    with pytest.raises(ValueError, match="dataset_fp"):
        audit["_check_tracking"](info, config, client)


def test_rejects_wrong_stage_and_unsafe_reference(workspace):
    for ref in ("football-board-sn/data/20261226-093010-abcd", "abc", "a/train/../b"):
        with pytest.raises(ValueError, match=r"引用|训练运行"):
            audit["verify"](ref)


@pytest.mark.parametrize(
    ("history", "error"),
    [
        ([(1, 0.1234567), (2, 0.8)], None),
        ([(1, 0.1234567)], "记录轮数"),
        ([(1, 0.1234567), (1, 0.1234567)], "重复"),
        ([(1, 0.1234567), (3, 0.8)], "越界"),
        ([(1, 0.1234567), (2, 0.79)], "不一致"),
    ],
)
def test_epochs_compare_raw_platform_and_tracking(tmp_path, history, error):
    for epoch, value in enumerate([0.1234567, 0.8], 1):
        append_epoch(
            tmp_path / "metrics.csv", {"epoch": epoch, **dict.fromkeys(METRIC_KEYS, value)}
        )
        append_csv_row(
            tmp_path / "framework" / "results.csv",
            {"epoch": epoch, **dict.fromkeys(METRIC_KEYS.values(), f"{value:.5g}")},
        )

    def get_history(run, key):
        assert run == "record"
        assert key in {name.replace("-", "_") for name in METRIC_KEYS}
        return [SimpleNamespace(step=i, value=v) for i, v in history]

    client = SimpleNamespace(get_metric_history=get_history)
    card = SimpleNamespace(
        task="segment", metrics=dict.fromkeys(METRIC_KEYS, 0.8), mlflow_run="record"
    )
    args = (tmp_path, client, card, {"epochs": 2})
    if error:
        with pytest.raises(ValueError, match=error):
            audit["_check_epochs"](*args)
    else:
        assert audit["_check_epochs"](*args) == 2


@pytest.mark.parametrize(
    ("key", "value"),
    [("batch", 2), ("seed", 137), ("amp", True), ("mask_ratio", 2), ("overlap_mask", 1)],
)
def test_refuse_changed_runtime_settings(key, value):
    expected = {
        "epochs": 80,
        "batch": 4,
        "amp": "bf16",
        "seed": 42,
        "imgsz": 960,
        "workers": 0,
        "cache": False,
        "deterministic": True,
        "overlap_mask": True,
        "mask_ratio": 4,
    }
    check = audit["_check_runtime"]
    assert check(expected, expected, "segment") == expected
    assert "mask_ratio" not in check(expected, expected, "obb")
    with pytest.raises(ValueError, match=key):
        check(expected, {**expected, key: value}, "segment")


def test_boundary_hook_evidence_must_match_recipe(tmp_path):
    from pitchside_ads.common.fileio import write_json

    check = audit["_check_boundary"]
    params = {"model": "yolo11s-seg.pt"}
    config = {"trainer": {"params": params}}
    args = {"task": "segment", "mask_ratio": 2}
    assert check(tmp_path, config, {}, args) is None
    spec = {"edge_gain": 1.0, "gap_gain": 1.0, "radius_px": 4, "span_px": 32}
    params.update(spec)
    info = {"board_boundary_sha256": "b" * 64}
    report = {
        "spec": spec,
        "mask_ratio": 2,
        "grid": [2, 16],
        "active_batches": 117,
        "ultralytics": "8.4",
    }
    path = tmp_path / "framework" / "boundary.json"
    write_json(path, report)
    assert check(tmp_path, config, info, args)["active_batches"] == 117
    with pytest.raises(ValueError, match="边界加权"):
        check(tmp_path, config, {"board_boundary_sha256": "x" * 64}, args)
    for changed in ({"active_batches": 0}, {"grid": [1, 8]}, {"spec": {}}):
        write_json(path, {**report, **changed})
        with pytest.raises(ValueError, match="边界加权"):
            check(tmp_path, config, info, args)


@pytest.mark.parametrize(
    "change", [None, "step", "wrong_tie", "count", "loss", "device", "arch", "source"]
)
def test_union_validation_and_history(tmp_path, change):
    from pitchside_ads.common.fileio import write_json
    from pitchside_ads.models.board_union import ARCH
    from pitchside_ads.train.trainers.board_union import DEFAULTS

    details = {"model": "yolo11s-seg.pt"}
    framework = {
        **DEFAULTS,
        "epochs": 2,
        "warmup_epochs": 1,
        "imgsz": 64,
        "device": "cpu",
        "amp": "fp32",
    }
    args = {**framework, "model": details["model"], "task": "segment", "optimizer": "AdamW"}
    scores = {"union_iou": 0.5, "pixel_precision": 0.75, "pixel_recall": 0.6}
    card = SimpleNamespace(
        arch=ARCH, task="segment", classes=["board"], mlflow_run="record", metrics=scores
    )
    entry = SimpleNamespace(dir=tmp_path, card=card)
    row = {
        **scores,
        "seg_loss": 1.5,
        "bce_loss": 0.8,
        "dice_loss": 0.7,
        "lr": 0.0005,
        "encoder_lr": 0.000075,
    }
    for i in (1, 2):
        append_epoch(tmp_path / "metrics.csv", {"epoch": i, **row})
        append_csv_row(tmp_path / "framework/results.csv", {"epoch": i, **row})
    doc = {
        "arch": ARCH,
        "best": {"epoch": 1, "metrics": scores},
        "train": 5,
        "val": 2,
        "updates": 4,
        "selection": "max(union_iou, -epoch)",
        "validation_threshold": 0.5,
        "device": "cpu",
        "shape": [32, 64],
        "parameters": 123,
        "torch": "2",
        "ultralytics": "8",
    }
    source = {
        k + "_sha256": "c" * 64 for k in ("union_data", "union_train", "union_optim", "decoder")
    }
    if change == "wrong_tie":
        doc["best"]["epoch"] = 2
    elif change == "count":
        doc["updates"] = 2
    elif change == "device":
        doc["device"] = "cuda:0"
    elif change == "arch":
        card.arch = "unrelated"
    elif change == "source":
        source["decoder_sha256"] = "truncated"
    write_json(tmp_path / "framework/union.json", doc)

    def history(run, key):
        value = 1.51 if change == "loss" and key == "seg_loss" else row[key]
        return [
            SimpleNamespace(step=i, value=value) for i in ((1, 1) if change == "step" else (1, 2))
        ]

    def check():
        config = {"framework": framework, "trainer": {"params": details}}
        return audit["_union_evidence"](
            entry,
            config,
            args,
            source,
            {"train": 5, "val": 2},
            SimpleNamespace(get_metric_history=history),
            False,
        )

    if change is None:
        verified = check()
        assert verified["epochs"] == 2 and verified["union"]["best"]["epoch"] == 1
        assert verified["checkpoint"] is None
    else:
        with pytest.raises(ValueError):
            check()


def test_logo_guard_checks_actual_augmented_samples(tmp_path):
    from pitchside_ads.common.fileio import write_json

    args = dict(
        task="obb",
        epochs=80,
        workers=0,
        degrees=20.0,
        mosaic=1.0,
        close_mosaic=10,
        rect=False,
        scale=0.5,
        translate=0.1,
        flipud=0.0,
        fliplr=0.5,
        shear=0,
        perspective=0,
        mixup=0,
        cutmix=0,
        copy_paste=0,
    )
    config = {"framework": args, "trainer": {"params": {"logo_strip": True}}}
    inputs = {"logo_strip_sha256": "b" * 64}
    path = tmp_path / "framework/logo_strip.json"
    evidence = {
        "stages": 2,
        "phases": [
            {"outputs": 1330, "stacked": 1330, "boxes": 17110, "filtered": 0},
            {"outputs": 190, "stacked": 0, "boxes": 690, "filtered": 0},
        ],
        "outputs": 1520,
        "stacked": 1330,
        "boxes": 17800,
        "filtered": 0,
        "min_margin": 8.2,
        "min_side": 12.0,
        "margin_px": 8,
        "gap_px": 16,
    }

    def check(folder, config, inputs, args):
        return audit["_check_logo"](folder, config, inputs, args, train_images=19)

    write_json(path, evidence)
    assert check(tmp_path, config, inputs, args)["stacked"] == 1330
    with pytest.raises(ValueError, match="degrees"):
        check(tmp_path, config, inputs, {**args, "degrees": 0.0})
    with pytest.raises(ValueError, match="长条拼接"):
        check(tmp_path, config, {"logo_strip_sha256": "z" * 64}, args)
    for bad in (
        {"stacked": 0},
        {"filtered": 1},
        {"min_side": 1.9},
        {"min_margin": -0.1},
        {"min_margin": 7.99},
        {"stages": 1},
        {"phases": []},
        {
            "stages": 1,
            "outputs": 1,
            "stacked": 1,
            "boxes": 1,
            "phases": [{"outputs": 1, "stacked": 1, "boxes": 1, "filtered": 0}],
        },
        {
            "phases": [
                dict(evidence["phases"][0], stacked=1329),
                dict(evidence["phases"][1], stacked=1),
            ]
        },
    ):
        write_json(path, {**evidence, **bad})
        with pytest.raises(ValueError, match="长条拼接"):
            check(tmp_path, config, inputs, args)


@pytest.mark.parametrize(
    ("imgsz", "shape"),
    [(960, [544, 960]), (1536, [864, 1536]), (1920, [1088, 1920])],
)
def test_union_shape_from_train_and_val_only(imgsz, shape):
    from pitchside_ads.data.core.model import Sample, Split

    check = audit["_check_union_shape"]
    split = Split("manual", {}, {"a.png": "train", "b.png": "val", "c.png": "test"})
    train = Sample("a.png", 1920, 1080, "labeled")
    val = Sample("b.png", 1280, 720, "labeled")
    test = Sample("c.png", 720, 1280, "labeled")
    samples = (train, val, test)
    check(shape, imgsz, samples, split)
    for wrong in (shape[::-1], [shape[0] - 32, shape[1]], [float(shape[0]), shape[1]]):
        with pytest.raises(ValueError, match="补边尺寸"):
            check(wrong, imgsz, samples, split)
    for missing in ((train,), (val,)):
        with pytest.raises(ValueError, match="缺少发布尺寸"):
            check(shape, imgsz, missing, split)
    portrait = Sample("b.png", 720, 1280, "labeled")
    with pytest.raises(ValueError, match="补边尺寸"):
        check(shape, imgsz, (train, portrait), split)


def test_checked_refinement_counts_have_correct_area_and_bounds():
    check = audit["_refinement_counts"]
    args = dict(imgsz=1536, epochs=32, fragment_gain=2.0, background_gain=4.0)
    report = dict(
        steps=800,
        min_area=1311,
        band_radius=8,
        fragment_steps=545,
        fragments=1000,
        region_pixels=2400000,
        background_steps=800,
        background_pixels=4000000000,
        background_at_half=40000000,
    )
    doc = dict(updates=800, train=100, shape=[864, 1536], refinement=report)
    check(doc, args)
    for key, bad in dict(
        steps=799,
        min_area=1310,
        band_radius=7,
        fragment_steps=801,
        fragments=544,
        region_pixels=1310999,
        background_steps=True,
        background_pixels=5000000000,
        background_at_half=4000000001,
        extra=1,
    ).items():
        with pytest.raises(ValueError):
            check({**doc, "refinement": report | {key: bad}}, args)
    for key in ("fragment_gain", "background_gain"):
        with pytest.raises(ValueError, match="未启用"):
            check(doc, args | {key: 0})
    off = {k: (n if k in ("steps", "min_area", "band_radius") else 0) for k, n in report.items()}
    check({**doc, "refinement": off}, args | dict(fragment_gain=0, background_gain=0))


@pytest.mark.parametrize("fusion, phase", [(False, True), (True, True), (True, False)])
def test_audit_semantic_counts_and_identity(tmp_path, monkeypatch, fusion, phase):
    from pitchside_ads.common.fingerprint import hash_file
    from pitchside_ads.models import dino_features as features

    check = audit["_context_counts"]
    assert audit["AUDITORS"]["board_context"] is audit["_context_evidence"]
    monkeypatch.setitem(check.__globals__, "pretrained_dir", lambda: tmp_path)
    file = tmp_path / features.FILENAME
    file.write_bytes(b"origin")
    monkeypatch.setattr(features, "SHA256", hash_file(file))
    monkeypatch.setattr(features, "N_BYTES", file.stat().st_size)
    inputs = {"semantic_sha256": features.SHA256} if fusion else {}
    args = dict(fusion=fusion, phase=phase, **inputs)
    record = {
        "steps": 2000,
        "frozen": features.PARAMETERS if fusion else 0,
        "trainable": 61,
        "semantic_shape": ([504, 896] if phase else [476, 840]) if fusion else None,
        "semantic_sha256": inputs.get("semantic_sha256"),
    }
    doc = dict(
        parameters=61 + record["frozen"],
        shape=[864, 1536] if phase else [544, 960],
        updates=2000,
        context=record,
    )
    check(doc, args, inputs)
    for key, value in (
        ("steps", 1999),
        ("frozen", 1),
        ("trainable", 60),
        ("semantic_sha256", "a" * 64),
        ("semantic_shape", [896, 504]),
    ):
        with pytest.raises(ValueError, match="语义训练"):
            check({**doc, "context": record | {key: value}}, args, inputs)
    with pytest.raises(ValueError, match="语义训练"):
        check(doc, args, {"semantic_sha256": "a" * 64})
    file.write_bytes(b"tamper")
    if fusion:
        with pytest.raises(ValueError, match="发布版本"):
            check(doc, args, inputs)
    else:
        check(doc, args, inputs)


def test_detects_drift_even_when_saved_digest_is_correct(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from pitchside_ads.common.fingerprint import hash_file
    from pitchside_ads.models import dino_features as features

    check = audit["_context_counts"]
    monkeypatch.setitem(check.__globals__, "pretrained_dir", lambda: tmp_path)
    model = torch.nn.Module()
    model.reader = torch.nn.Linear(2, 1).requires_grad_(False)
    model.projection = torch.nn.Linear(1, 1)
    path = tmp_path / features.FILENAME
    torch.save(model.reader.state_dict(), path)
    monkeypatch.setattr(features, "PARAMETERS", 3)
    monkeypatch.setattr(features, "SHA256", hash_file(path))
    monkeypatch.setattr(features, "N_BYTES", path.stat().st_size)
    inputs = {"semantic_sha256": features.SHA256}
    args = dict(fusion=True, phase=True, **inputs)
    record = dict(steps=2000, frozen=3, trainable=2, semantic_shape=[504, 896], **inputs)
    doc = dict(updates=2000, shape=[864, 1536], parameters=5, context=record)
    check(doc, args, inputs, model)
    model.reader.requires_grad_(True)
    with pytest.raises(ValueError, match="可训练参数量"):
        check(doc, args, inputs, model)
    model.reader.requires_grad_(False)
    with torch.no_grad():
        model.reader.bias.add_(0.001)
    with pytest.raises(ValueError, match="冻结张量"):
        check(doc, args, inputs, model)


@pytest.mark.parametrize("bad", ["missing", "type", "test", "train", "val", "yaml"])
def test_temporary_copy_is_bound_to_two_published_parts(tmp_path, bad):
    from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file

    path = tmp_path / "data.yaml"
    path.write_bytes(b"test-only-config")
    parts = {}
    for part in ("train", "val"):
        (tmp_path / part).mkdir()
        (tmp_path / part / "item").write_bytes(part.encode())
        parts[part] = fingerprint_folder(tmp_path / part)
    evidence = {"temporary": True, "yaml_sha256": hash_file(path), "parts": parts}
    audit["_check_training_copy"](path, evidence)
    if bad == "missing":
        evidence = None
    elif bad == "type":
        evidence["temporary"] = 1
    elif bad == "yaml":
        path.write_bytes(b"changed")
    else:
        parts[bad] = "different"
    with pytest.raises(ValueError, match="临时副本"):
        audit["_check_training_copy"](path, evidence)

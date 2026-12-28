"""固定标志对照只能使用全量训练集并逐轮验证 val，旧训练器保持原行为。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.train.trainers import yolo

CHECK = run_path(str(Path(__file__).resolve().parents[2] / "scripts/verify_training.py"))[
    "_check_optimizer"
]
VALID = {"split": "val", "val": True, "fraction": 1.0}
INVALID = [
    {"split": "train"},
    {"split": "test"},
    {"split": None},
    {"val": False},
    {"val": 1},
    {"val": "true"},
    {"val": None},
    {"fraction": 0.5},
    {"fraction": True},
    {"fraction": False},
    {"fraction": None},
]
OPTIMIZER = dict(
    optimizer="AdamW",
    warmup_bias_lr=0.0,
    nbs=8,
    lr0=0.00025,
    lrf=0.01,
    momentum=0.9,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    cos_lr=False,
    compile=False,
)


@pytest.mark.parametrize(
    ("options", "valid"),
    [({}, True), (VALID, True), ({"fraction": 1}, True), *((bad, False) for bad in INVALID)],
)
def test_logo_preflight_keeps_defaults_and_rejects_overrides(tmp_path, monkeypatch, options, valid):
    pytest.importorskip("ultralytics")
    monkeypatch.setattr(yolo, "pretrained_dir", lambda: tmp_path)
    trainer = yolo.UltralyticsTrainer(optimizer_trace=True)
    (tmp_path / trainer.model).touch()
    data = tmp_path / "data.yaml"
    data.write_text("{}", encoding="utf-8")
    framework = {**OPTIMIZER, "mosaic": 1.0, "amp": False, **options}
    job = SimpleNamespace(data_yaml=data, task="obb", classes=("logo",), framework=framework)
    before = fingerprint_of(framework)
    errors = trainer.preflight(job)
    assert fingerprint_of(framework) == before
    if not valid:
        assert any("split=val" in error for error in errors)
    else:
        assert not errors
    if options == {"split": "train"}:
        assert not yolo.UltralyticsTrainer().preflight(job)


def _check(folder, framework, runtime):
    config = {"trainer": {"params": {"optimizer_trace": True}}, "framework": framework}
    inputs = {"optimizer_trace_sha256": "a" * 64}
    return CHECK(folder, config, inputs, {"task": "obb", **runtime}, train_images=19)


@pytest.mark.parametrize("which", ["framework", "args"])
@pytest.mark.parametrize("change", [*INVALID, *VALID])
def test_logo_archive_requires_effective_parameters(tmp_path, which, change):
    good = OPTIMIZER | VALID
    bad = good.copy()
    if isinstance(change, str):
        del bad[change]
    else:
        bad.update(change)
    framework, runtime = (bad, good) if which == "framework" else (good, bad)
    with pytest.raises(ValueError, match="split=val"):
        _check(tmp_path, framework, runtime)


def test_logo_archive_passes_valid_trace_and_skips_legacy(tmp_path):
    legacy = {"trainer": {"params": {}}}
    assert CHECK(tmp_path, legacy, {}, {"split": "train"}, train_images=19) is None
    good = OPTIMIZER | VALID
    write_json(tmp_path / "framework" / "optimizer_trace.json", {"events": []})
    with patch("pitchside_ads.train.optimizer_trace.verify_trace") as verify:
        _check(tmp_path, good, good)
        verify.assert_called_once_with({"events": []}, good, train_images=19)

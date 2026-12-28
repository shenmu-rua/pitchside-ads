"""用临时合成图、标注及小型模型检查标志投影初始化，不加载真实权重或数据。"""

from __future__ import annotations

import math
import random
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if any(find_spec(name) is None for name in ("torch", "ultralytics", "cv2")):
    pytest.skip("未安装训练依赖", allow_module_level=True)
else:
    import cv2
    import numpy as np
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.obb import OBBTrainer

    from pitchside_ads.common.fingerprint import fingerprint_of
    from pitchside_ads.train import logo_prototype as proto
    from pitchside_ads.train.logo_strip import LogoStripTrainer
    from pitchside_ads.train.logo_window import LogoWindowTrainer


@pytest.fixture(scope="module", autouse=True)
def _threads():
    n = torch.get_num_threads()
    torch.set_num_threads(min(n, 2))
    try:
        yield
    finally:
        torch.set_num_threads(n)


def _trainer(folder, cls=proto.LogoPrototypeTrainer):
    t = cls.__new__(cls)
    t.world_size = 0
    t.args = get_cfg(
        overrides={"task": "obb", "imgsz": 960, "batch": 4, "data": str(folder / "data.yaml")}
    )
    t.save_dir = folder.parent / "framework"
    t.data = {"nc": 1, "channels": 3, "names": {0: "logo"}, "train": str(folder / "train/images")}
    return t


@pytest.fixture
def sample(tmp_path):
    folder = tmp_path / "run/trainval-synthetic"
    train = folder / "train"
    (folder.parent / "framework").mkdir(parents=True)
    folder.mkdir()
    (folder / "data.yaml").write_text("train: train/images\nnames: [logo]\n", encoding="utf-8")
    records = []
    # 12×4 + 7×3 = 69，形状和数量能通过检查，摘要必须与既有训练集不同。
    for i in range(19):
        rel = Path("train") / f"game{i // 5}" / f"frame{i:02d}"
        image = train / "images" / rel.with_suffix(".png")
        label = train / "labels" / rel.with_suffix(".txt")
        for path in (image, label):
            path.parent.mkdir(parents=True, exist_ok=True)
        raw = cv2.imencode(".png", np.full((32, 64, 3), i, dtype=np.uint8))[1].tobytes()
        rows = []
        for j in range(4 if i < 12 else 3):
            x, y = j * 0.2 + 0.05, j * 0.2 + 0.2
            rows.append(f"0 {x} .2 {y} .2 {y} .6 {x} .6")
        text = ("\n".join(rows) + "\n").encode()
        image.write_bytes(raw)
        label.write_bytes(text)
        records.append(
            [image.relative_to(train).as_posix(), sha256(raw).hexdigest(), sha256(text).hexdigest()]
        )
    return folder, fingerprint_of(records)


def test_only_this_training_copy(sample):
    folder, digest = sample
    assert digest != proto.TRAIN_FP
    t = _trainer(folder)
    for part in ("val", "test"):
        sentinel = folder / part / "images/train/outside/stray.png"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(b"must not be decoded")
    pairs = proto._support_files(t)
    assert len(pairs) == 19
    assert all(
        img.is_relative_to(folder / "train/images/train")
        and label.is_relative_to(folder / "train/labels/train")
        and img.stem == label.stem
        for img, label in pairs
    )
    for part in ("val", "test"):
        other = _trainer(folder)
        other.data["train"] = str(folder / part / "images")
        with pytest.raises(ValueError):
            proto._support_files(other)
    for wrong in (
        folder / "train/../data.yaml",
        folder / "train/data.yaml",
        folder.parent / "data.yaml",
    ):
        other = _trainer(folder)
        other.args.data = str(wrong)
        with pytest.raises(ValueError):
            proto._support_files(other)
    other = _trainer(folder)
    other.save_dir = folder.parent / "other/framework"
    with pytest.raises(ValueError):
        proto._support_files(other)
    pairs[-1][1].rename(pairs[-1][1].with_name("mismatched.txt"))
    with pytest.raises(ValueError):
        proto._support_files(t)


def test_redirected_image_is_refused_before_reading(sample, monkeypatch):
    folder, _ = sample
    t = _trainer(folder)
    image = proto._support_files(t)[0][0]
    real_resolve = Path.resolve

    def redirect(path, *args, **kwargs):
        if path == image:
            return folder / "val/images/train/outside/stray.png"
        return real_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirect)
    with pytest.raises(ValueError):
        proto._support_files(t)


class _Assigner(torch.nn.Module):
    def __init__(self, missing):
        super().__init__()
        self.missing = missing

    def forward(self, scores, counts):
        # 若随机投影进入分配，这个断言会先于证据校验失败。
        assert scores.count_nonzero() == 0
        n = len(counts)
        ids = torch.arange(8).repeat(n, 3)
        positive = ids < counts[:, None]
        if self.missing:
            positive[:, -8:] = False
        return None, None, positive.float().unsqueeze(-1), positive, ids


class _Criterion:
    def __init__(self, missing):
        self.assigner = _Assigner(missing)

    def loss(self, raw, batch):
        self.assigner(raw["scores"], batch["batch_idx"].bincount())


class _TinyOBB(torch.nn.Module):
    """保留三层投影、BN 和 assigner 接口，特征和质量在 CPU 现场生成。"""

    def __init__(self, missing=False):
        super().__init__()
        self.stride = torch.tensor([8, 16, 32])
        self.bn = torch.nn.BatchNorm2d(3)
        self.missing = missing
        head = torch.nn.Module()
        head.cv3 = torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.Conv2d(128, 1, 1)) for _ in range(3)]
        )
        for stride, branch in zip((8, 16, 32), head.cv3, strict=True):
            torch.nn.init.constant_(branch[-1].bias, math.log(5 / (640 / stride) ** 2))
        self.model = torch.nn.ModuleList([head])

    def init_criterion(self):
        return _Criterion(self.missing)

    def forward(self, img):
        assert not torch.is_grad_enabled() and self.training
        self.bn(img)
        x = torch.zeros(len(img), 128, 1, 8)
        x[:, 0, 0] = torch.arange(8)
        scores = [branch(x * (i + 1)).flatten(2) for i, branch in enumerate(self.model[-1].cv3)]
        return {"scores": torch.cat(scores, dim=-1)}


def _snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("failure", ["wrong_support", "missing_last_level", None])
def test_all_levels_commit_together(sample, monkeypatch, failure):
    folder, digest = sample
    t = _trainer(folder)
    # 直接测校准内核，缩小合成画布。正式 get_model 仍只接受 960。
    t.args.imgsz = 64
    model = _TinyOBB(missing=failure == "missing_last_level").eval()
    pairs = proto._support_files(t)
    before = _snapshot(model)
    if failure != "wrong_support":
        monkeypatch.setattr(proto, "TRAIN_FP", digest)
    if failure:
        with pytest.raises(ValueError):
            proto._calibrate(model, t, pairs)
        assert all(torch.equal(value, before[k]) for k, value in model.state_dict().items())
    else:
        data = proto._calibrate(model, t, pairs)
        assert data["train_fingerprint"] == digest
        assert data["train_images"] == 19 and data["forward_batches"] == 5
        assert data["covered_boxes"] == data["train_boxes"] == 69
        assert data["backward_batches"] == data["optimizer_steps"] == 0
        assert [row["covered_boxes"] for row in data["levels"]] == [69, 69, 69]
        changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
        assert changed == {
            f"model.0.cv3.{i}.0.{kind}" for i in range(3) for kind in ("weight", "bias")
        }
        assert sum(before[k].numel() for k in changed) == data["parameters"] == 387
        other = _TinyOBB().eval()
        replay = proto._calibrate(other, t, pairs)
        for a, b in zip(data["levels"], replay["levels"], strict=True):
            assert a["before_sha256"] != b["before_sha256"]
            assert a["after_sha256"] == b["after_sha256"]
    assert not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    assert all(p.grad is None for p in model.parameters())


def _random_state():
    numpy_state = np.random.get_state()
    return (
        random.getstate(),
        numpy_state[0],
        numpy_state[1].tobytes(),
        numpy_state[2:],
        torch.get_rng_state().numpy().tobytes(),
        torch.get_num_threads(),
    )


@pytest.mark.parametrize(
    ("base", "cls"),
    [
        (OBBTrainer, proto.LogoPrototypeTrainer),
        (LogoStripTrainer, proto.LogoStripPrototypeTrainer),
        (LogoWindowTrainer, proto.LogoWindowPrototypeTrainer),
    ],
)
def test_original_trainer_lifecycle_and_failure_recovery(base, cls, sample, monkeypatch):
    assert issubclass(cls, base)
    for method in ("build_dataset", "_close_dataloader_mosaic", "_model_train", "save_model"):
        assert getattr(cls, method) is getattr(base, method)
    folder, _ = sample
    t = _trainer(folder, cls)
    path = folder.parent / "yolo11s-obb.pt"
    path.write_bytes(b"synthetic checkpoint")
    weights = SimpleNamespace(pt_path=str(path), names=list(range(15)))
    with pytest.raises(ValueError):
        t.get_model(weights=weights)
    monkeypatch.setattr(proto, "SOURCE_SHA", sha256(path.read_bytes()).hexdigest())
    sentinel = object()
    calls = []

    def calibrate(model, trainer, pairs):
        assert model is sentinel and trainer is t and len(pairs) == 19
        random.random()
        np.random.rand()
        torch.rand(3)
        calls.append(True)
        if len(calls) == 1:
            raise ValueError("模拟校准失败")
        return {"levels": [1, 2, 3]}

    monkeypatch.setattr(proto, "_calibrate", calibrate)
    with patch.object(OBBTrainer, "get_model", return_value=sentinel) as build:
        before = _random_state()
        with pytest.raises(ValueError, match="模拟校准失败"):
            t.get_model(cfg="dummy", weights=weights, verbose=False)
        assert before == _random_state() and not hasattr(t, "_prototype")
        assert t.get_model(cfg="dummy", weights=weights, verbose=False) is sentinel
        assert before == _random_state()
        build.assert_called_with(cfg="dummy", weights=weights, verbose=False)
        t.prototype_evidence()["levels"].pop()
        assert t.prototype_evidence() == {"levels": [1, 2, 3]}
        with pytest.raises(ValueError):
            t.get_model(cfg="dummy", weights=weights, verbose=False)
        assert build.call_count == len(calls) == 2


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("resume", True),
        ("task", "detect"),
        ("pretrained", False),
        ("imgsz", 640),
        ("batch", 8),
        ("fraction", 0.8),
        ("names", {0: "board"}),
        ("nc", 2),
        ("world_size", 2),
    ],
)
def test_incompatible_arguments_block_initialization_before_io(tmp_path, key, bad):
    t = _trainer(tmp_path)
    if key in t.data:
        t.data[key] = bad
    elif key == "world_size":
        t.world_size = bad
    else:
        setattr(t.args, key, bad)
    with pytest.raises(ValueError):
        t.get_model(weights=SimpleNamespace(names=list(range(15))))


def test_projection_center_and_norm_limit():
    mean = torch.tensor([1.0, 2.0], dtype=torch.float64)
    w, b = proto._projection(mean + torch.tensor([3.0, 4.0]), mean)
    torch.testing.assert_close(w, torch.tensor([3 / 25, 4 / 25], dtype=torch.float64))
    assert b.item() == pytest.approx(-11 / 25)
    w, b = proto._projection(mean + torch.tensor([1.0, 0.0]), mean)
    assert float(w.norm()) == pytest.approx(1 / math.sqrt(3))
    assert float(w @ mean + b) == pytest.approx(0.0)
    for value in [0.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            proto._projection(torch.full_like(mean, value), torch.zeros_like(mean))


@torch.no_grad()
def test_quality_weighting_and_per_image_deduplication():
    level = proto._Level()
    features = torch.zeros(2, 128, 3)
    features[:, 0] = torch.tensor([[1, 3, 2], [2, 10, 12]])
    scores = torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.25, 0.5]])
    idx = torch.tensor([[0, 0, 0], [0, 1, 1]])
    assert level.add(features, scores, idx) == {(0, 0), (1, 1)}
    layer = torch.nn.Conv2d(128, 1, 1)
    w, b, details = level.fit(layer, 8)
    assert details["locations"] == 6 and details["positive"] == 3 and details["covered_boxes"] == 2
    assert float(w.flatten()[0]) == pytest.approx(1 / (9.0 - 5.0))
    assert float(b.item() - layer.bias.item()) == pytest.approx(-5.0 / 4)
    for value in [-1.0, float("nan"), 1.5]:
        with pytest.raises(ValueError):
            level.add(features, torch.full_like(scores, value), idx)


@pytest.mark.parametrize(
    "label",
    [
        "0 0 1 2",
        "1 .1 .1 .3 .1 .3 .3 .1 .3",
        "0 nan .1 .3 .1 .3 .3 .1 .3",
        "0 .1 .1 .1 .1 .1 .1 .1 .1",
    ],
)
def test_invalid_obb(tmp_path, label):
    image = tmp_path / "image.png"
    image.write_bytes(cv2.imencode(".png", np.zeros((32, 128, 3), dtype=np.uint8))[1].tobytes())
    text = tmp_path / "label.txt"
    text.write_text(label, encoding="utf-8")
    with pytest.raises(ValueError):
        proto._batch([(image, text)], 128, [])


@pytest.mark.parametrize(
    "bad", [None, "fraction", "version", "pretrained", "nbs", "optimizer_trace"]
)
def test_prototype_requires_matching_registered_task_and_full_copy(workspace, bad):
    from pitchside_ads.common.paths import pretrained_dir
    from pitchside_ads.train.prototype_audit import VERSION
    from pitchside_ads.train.registry import TRAINERS

    name, release = VERSION.split("@")
    cfg = {
        "model": "yolo11s-obb.pt",
        "optimizer_trace": bad != "optimizer_trace",
        "logo_prototype": True,
    }
    trainer = TRAINERS.get("ultralytics")(
        **TRAINERS.check_params("ultralytics", cfg, where="synthetic")
    )
    pretrained_dir().mkdir(exist_ok=True, parents=True)
    (pretrained_dir() / cfg["model"]).write_bytes(b"synthetic")
    assert trainer.input_files()["logo_prototype"].name == "logo_prototype.py"
    args = dict(
        trainer.defaults(),
        batch=4,
        imgsz=960,
        optimizer="AdamW",
        warmup_bias_lr=0.0,
        nbs=8,
        workers=0,
        amp="bf16",
    )
    if bad in {"fraction", "pretrained", "nbs"}:
        args[bad] = {"fraction": 0.5, "pretrained": False, "nbs": 64}[bad]
    data = workspace / "synthetic.yaml"
    data.write_text("{}", encoding="utf8")
    job = SimpleNamespace(
        data_yaml=data,
        framework=args,
        task="obb",
        classes=("logo",),
        version=SimpleNamespace(dataset=name, version="unknown" if bad == "version" else release),
    )
    errors = trainer.preflight(job)
    assert bool(errors) == bool(bad), errors
    if errors:
        assert any("原型初始化" in error for error in errors)

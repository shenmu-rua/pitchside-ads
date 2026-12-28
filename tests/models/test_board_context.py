"""语义残差、严格回读、低成本无融合组与概率预测器。"""

from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models import board_context as ctx
from pitchside_ads.models.board_union import PHASE_ARCH
from pitchside_ads.models.predictor import PREDICTORS
from pitchside_ads.train.board_optim import MovingAverage, optimizer_for


def test_context_registration(tmp_path):
    entry = PREDICTORS.entry("board-context")
    assert entry.meta["mask_kind"] == "probability"
    assert ctx.context_arch(False, True) == ctx.ARCH
    assert ctx.context_arch(True, True) == ctx.DETAIL_ARCH
    assert ctx.context_arch(True, False) == PHASE_ARCH
    card = _entry(tmp_path, "unknown")
    with pytest.raises(ConfigError, match="模型卡"):
        entry.obj(card)
    for invalid in [(False, False), ("yes", True), (True, 0)]:
        with pytest.raises(ConfigError):
            ctx.context_arch(*invalid)


def _entry(tmp_path, arch):
    card = SimpleNamespace(task="segment", classes=["board"], imgsz=96, arch=arch)
    return SimpleNamespace(card=card, weights=tmp_path / "best.pt")


def _fake_reader(features, *, stride):
    import torch
    from torch import nn

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.grid = nn.Parameter(features["grid"], requires_grad=False)

        def forward(self, x):
            h, w = x.shape[-2:]
            a = self.grid[None].expand(len(x), -1, h // stride, w // stride)
            return a, torch.neg(a)

    return Reader()


@pytest.mark.parametrize(("phase", "fusion"), [(True, False), (True, True), (False, True)])
def test_context_roundtrip_and_gradients(tmp_path, monkeypatch, phase, fusion):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("cv2")
    monkeypatch.setattr(
        ctx,
        "frozen_reader",
        _fake_reader if fusion else lambda *_a, **_kw: pytest.fail("无语义组不应载入额外权重"),
    )
    arch = ctx.context_arch(phase, fusion)
    features = {"grid": torch.rand(384, 1, 1)} if fusion else None
    model = ctx.build_context(None, phase=phase, features=features)
    optimizer = optimizer_for(model, lr=0.001, encoder_lr=0.00015, weight_decay=0.01)
    assert {id(x) for x in optimizer.param_groups[0]["params"]} == {
        id(x) for x in model.encoder.parameters()
    }
    ema = MovingAverage(model)
    sample = torch.rand(2, 3, 96, 96)
    logits = model(sample)
    assert logits.shape == (2, 96, 96)
    logits.square().mean().backward()
    if fusion:
        assert model.reader.grid.grad is None
        assert model.adapter[-1].bias.grad.abs().sum() > 0
        assert model.local.detail[-1].weight.grad.abs().sum() > 0
        before = model.reader.grid.clone()
    optimizer.step()
    ema.update(model)
    if fusion:
        assert torch.equal(ema.model.reader.grid, before)
        assert torch.equal(model.reader.grid, before)
    entry = _entry(tmp_path, arch)
    args = {"imgsz": 96, "phase": phase, "fusion": fusion}
    if fusion:
        args["semantic_sha256"] = ctx.SHA256
    state = {
        "arch": arch,
        "task": "segment",
        "classes": ["board"],
        "args": args,
        "model": ema.model.state_dict(),
    }
    torch.save(state, entry.weights)
    restored, metadata = ctx.load_context(entry.weights, "cpu", expected_arch=arch)
    assert args == metadata
    assert torch.equal(ema.model(sample), restored(sample))
    predictor = PREDICTORS.get("board-context")(entry, device="cpu")
    field = predictor.predict_probabilities(Image.new("RGB", (83, 47)))
    assert field.shape == (47, 83) and 0 <= field.min() <= field.max() <= 1
    assert predictor.mask_device == "cpu"


@pytest.mark.parametrize(
    "key",
    ["arch", "task", "classes", "args", "model", "phase", "imgsz", "fusion", "semantic_sha256"],
)
def test_invalid_context_rejected_before_network(tmp_path, key):
    torch = pytest.importorskip("torch")
    args = {"imgsz": 960, "phase": False, "fusion": True, "semantic_sha256": ctx.SHA256}
    state = {"arch": ctx.ARCH, "task": "segment", "classes": ["board"], "args": args, "model": {}}
    del (state if key in state else args)[key]
    path = tmp_path / "bad.pt"
    torch.save(state, path)
    with pytest.raises(ConfigError):
        ctx.load_context(path, "cpu", expected_arch=ctx.ARCH)

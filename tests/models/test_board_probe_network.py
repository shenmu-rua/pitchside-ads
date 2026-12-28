"""冻结语义分支和独立线性头。仅在 CPU 生成合成张量。"""

from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models import board_probe as probe
from pitchside_ads.models import dino_features as dino
from pitchside_ads.models.predictor import PREDICTORS


def test_predictor_contract_and_lazy_load(tmp_path):
    entry = PREDICTORS.entry("board-probe")
    assert entry.meta["mask_kind"] == "probability"
    assert {"torch", "cv2"} <= set(entry.meta["requires"])
    assert "ultralytics" not in entry.meta["requires"]
    card = SimpleNamespace(task="segment", classes=["board"], arch=probe.ARCH, imgsz=96)
    model = SimpleNamespace(card=card, weights=tmp_path / "missing")
    runner = entry.obj(model, device="cpu")
    assert runner.network is None and runner.imgsz == 96
    with pytest.raises(ConfigError):
        entry.obj(model, imgsz=128)
    with pytest.raises(ConfigError):
        entry.obj(model, hflip=1)
    card.arch = "other"
    with pytest.raises(ConfigError):
        entry.obj(model)


def test_every_pixel_uses_its_own_linear_projection_in_row_major_order():
    torch = pytest.importorskip("torch")

    class Reader(torch.nn.Module):
        def forward(self, rgb):
            a = rgb.new_zeros((1, 384, 2, 4))
            a[0, 0] = torch.arange(8).view(2, 4) * 1000
            return a, torch.zeros_like(a)

    head = torch.nn.Conv2d(768, 256, 1)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.arange(256))
        head.weight[:, 0].fill_(1)
    model = probe.join(Reader().eval(), head)
    x = torch.zeros(1, 3, 32, 64, requires_grad=True)
    logits = model(x)
    assert logits.shape == (1, 32, 64)
    for i in range(8):
        y, start = (i // 4) * 16, (i % 4) * 16
        tile = logits[0, y : y + 16, start : start + 16]
        assert torch.equal(tile, i * 1000 + torch.arange(256).view(16, 16))
    logits.mean().backward()
    assert x.grad is None and head.weight.grad.norm() > 0
    for invalid in (x[:, :, :-1], x[:, :, :, 1:], x[0], x[:0], x[:, :1], x.byte()):
        with pytest.raises(ConfigError):
            model(invalid)


def test_full_dinov2_structure_backward_updates_only_the_probe(monkeypatch):
    torch = pytest.importorskip("torch")
    template = {}

    class Captured(Exception):
        pass

    def capture(reader, *args, **kwargs):
        template.update(reader.state_dict())
        raise Captured

    # 在 meta 上读出真实网络的张量形状，用独立随机数替代所有预训练参数。
    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.Module, "load_state_dict", capture)
        with pytest.raises(Captured):
            dino.frozen_reader({"placeholder": torch.zeros(1)}, stride=16)
    rng = torch.Generator().manual_seed(27)
    state = {k: torch.randn(t.shape, generator=rng).mul_(0.01) for k, t in template.items()}
    network = probe.build(state).train()
    assert not any(m.training for m in network.reader.modules())
    assert sum(p.numel() for p in network.reader.parameters()) == dino.PARAMETERS == 22_056_576
    learn = {name: p for name, p in network.named_parameters() if p.requires_grad}
    assert set(learn) == {"head.weight", "head.bias"}
    assert sum(p.numel() for p in learn.values()) == probe.TRAINABLE == 196_864
    x = torch.rand((2, 3, 32, 64), generator=rng, requires_grad=True)
    out = network(x)
    assert out.shape == (2, 32, 64) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert x.grad is None
    assert all(not p.requires_grad and p.grad is None for p in network.reader.parameters())
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in learn.values())
    assert probe.STRIDE == 16 and dino.patch_size(544, 960, probe.STRIDE) == (476, 840)


def test_wrong_stage_and_arch_fail_before_reading_checkpoint(tmp_path):
    pytest.importorskip("torch")
    with pytest.raises(ConfigError, match="架构"):
        probe.load(tmp_path / "unused", "cpu", expected_arch="yolo11s-dinov2-board-union-v1")


def test_feature_reader_must_be_frozen_and_spatially_aligned():
    torch = pytest.importorskip("torch")
    reader = torch.nn.Conv2d(3, 384, 1)
    head = torch.nn.Conv2d(768, 256, 1)
    with pytest.raises(ConfigError, match="冻结"):
        probe.join(reader.eval(), head)
    with pytest.raises(ConfigError, match="冻结"):
        probe.join(reader.requires_grad_(False).train(), head)

    class Misaligned(torch.nn.Module):
        def forward(self, x):
            return (x.new_zeros((1, 384, 4, 2)),) * 2

    with pytest.raises(ConfigError, match="图块排列"):
        probe.join(Misaligned().eval(), head)(torch.zeros(1, 3, 32, 64))

"""冻结整图分支的权重、矩形网格、反向与可选依赖边界。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models import dino_features as dino


@pytest.mark.parametrize(
    ("shape", "stride", "size"),
    [
        ((544, 960), 16, (476, 840)),
        ((864, 1536), 24, (504, 896)),
        ((1536, 864), 24, (896, 504)),
        ((32, 1536), 24, (14, 896)),
        ((1, 1), 16, (14, 14)),
        ((40, 56), 16, (42, 56)),
    ],
)
def test_patch_size(shape, stride, size):
    assert dino.patch_size(*shape, stride) == size


@pytest.mark.parametrize("args", [(0, 1, 16), (1, -1, 16), (True, 1, 16), (16, 1, 2), (1, 2, 16.0)])
def test_invalid_grid(args):
    with pytest.raises(ConfigError):
        dino.patch_size(*args)


def test_pretrained_requires_exact_bytes_before_deserialization(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    path = tmp_path / dino.FILENAME
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("禁止加载未核验的文件"))
    with pytest.raises(ConfigError, match="读取"):
        dino.read_pretrained(path)
    monkeypatch.setattr(dino, "N_BYTES", 4)
    for s in [b"abcd", b"abc", b"abcde"]:
        path.write_bytes(s)
        with pytest.raises(ConfigError, match="SHA-256"):
            dino.read_pretrained(path)


def test_invalid_state():
    torch = pytest.importorskip("torch")
    for state in ({}, None, {"cls": "1"}, {"cls": torch.zeros(1).half()}, {"cls": torch.zeros(1)}):
        with pytest.raises(ConfigError):
            dino.frozen_reader(state, stride=16)


def test_synthetic_reader_has_no_gradient_but_projection_learns(monkeypatch):
    torch = pytest.importorskip("torch")

    # 按真实结构构造合成状态，不能把缺少权重的模型用于推理。
    class Captured(Exception):
        pass

    template = {}

    def capture(model, state, **options):
        template.update(model.state_dict())
        raise Captured

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.Module, "load_state_dict", capture)
        with pytest.raises(Captured):
            dino.frozen_reader({"probe": torch.zeros(1)}, stride=16)

    rng = torch.Generator().manual_seed(7)
    state = {k: torch.randn(v.shape, generator=rng) * 0.01 for k, v in template.items()}
    before = torch.get_rng_state()
    reader = dino.frozen_reader(state, stride=16).train()
    assert torch.equal(before, torch.get_rng_state())
    assert not any(m.training for m in reader.modules())
    assert sum(x.numel() for x in reader.parameters()) == dino.PARAMETERS
    x = torch.rand(2, 3, 48, 80, requires_grad=True)
    a, b = reader(x)
    assert a.shape == b.shape == (2, 384, 3, 5) and not torch.equal(a, b)
    assert not a.requires_grad and not b.requires_grad
    head = torch.nn.Conv2d(768, 1, 1)
    head(torch.cat([a, b], dim=1)).sum().backward()
    assert head.weight.grad.abs().sum() > 0 and x.grad is None
    assert all(p.grad is None and not p.requires_grad for p in reader.parameters())
    for wrong in (x * 0 - 1, x * float("nan"), x[:, 0], x.byte(), x[:0]):
        with pytest.raises(ConfigError):
            reader(wrong)

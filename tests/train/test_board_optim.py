"""并集分割的可手算目标、学习率和平均权重。"""

import math

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.train.board_optim import MovingAverage, lr_multiplier, optimizer_for, union_loss


def test_warmup_cosine_and_cooldown():
    rates = [lr_multiplier(i, 2000, 75, 0.05) for i in range(1, 2001)]
    assert rates[0] == 1 / 75
    assert max(rates) == rates[74] == 1
    assert rates[:75] == sorted(rates[:75])
    assert rates[74:] == sorted(rates[74:], reverse=True)
    assert rates[-1] == 0.05
    assert lr_multiplier(1, 1, 0, 0.5) == 1


@pytest.mark.parametrize("args", [(0, 5, 1, 0.05), (3, 2, 1, 0.05), (3, 3, 3, 0.05), (1, 4, 0, 0)])
def test_bad_schedule(args):
    with pytest.raises(ConfigError):
        lr_multiplier(*args)


@pytest.mark.parametrize("weighted", [False, True])
def test_bce_edges_and_dice_are_separable(weighted):
    torch = pytest.importorskip("torch")
    x = torch.zeros((1, 1, 6), requires_grad=True)
    y = torch.tensor([[[0, 0, 0, 1, 1, 1]]])
    bce, dice = union_loss(x, y, positive_weight=2.0, edge_gain=float(weighted), radius=1)
    assert bce.item() == pytest.approx(1.5 * math.log(2))
    assert dice.item() == pytest.approx(1 - 4 / 7)
    bce.backward()
    grad = x.grad.flatten().tolist()
    factor = 2 if weighted else 1
    assert grad[0] == pytest.approx(0.5 / (6 + 2 * int(weighted)))
    assert grad[2] == pytest.approx(grad[0] * factor)
    assert grad[3] == pytest.approx(-grad[0] * factor * 2)
    assert grad[5] == pytest.approx(-grad[0] * 2)


@pytest.mark.parametrize("fill", [0, 1])
def test_uniform_target_has_no_artificial_edges(fill):
    torch = pytest.importorskip("torch")
    x = torch.full((2, 11, 11), 1.0, dtype=torch.bfloat16, requires_grad=True)
    y = torch.full_like(x, fill)
    params = {"positive_weight": 2.0, "radius": 4}
    plain = union_loss(x, y, edge_gain=0, **params)
    weighted = union_loss(x, y, edge_gain=1, **params)
    assert all(a.dtype == torch.float32 and a == b for a, b in zip(plain, weighted, strict=True))
    sum(weighted).backward()
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ConfigError):
        union_loss(x, y[:1], edge_gain=1, **params)


def test_lr_groups_and_independent_moving_average():
    torch = pytest.importorskip("torch")
    net = torch.nn.Module()
    net.encoder = torch.nn.BatchNorm2d(3)
    net.output = torch.nn.Conv2d(3, 1, 1)
    opt = optimizer_for(net, lr=0.001, encoder_lr=0.00015, weight_decay=0.01)
    assert [g["lr"] for g in opt.param_groups] == [0.00015, 0.001]
    assert [id(p) for g in opt.param_groups for p in g["params"]] == [
        id(p) for p in net.parameters()
    ]
    ema = MovingAverage(net)
    assert not ema.model.training and not any(p.requires_grad for p in ema.model.parameters())
    with torch.no_grad():
        net.encoder.weight.fill_(4)
        net.encoder.num_batches_tracked.add_(1)
    ema.update(net)
    old = 0.99 * (1 - math.exp(-0.01))
    assert ema.model.encoder.weight[0].item() == pytest.approx(4 - 3 * old)
    assert ema.model.encoder.num_batches_tracked.item() == 1
    assert ema.step == 1 and net.encoder.weight[0].item() == 4


def test_modulation_only_reweights_bce_and_has_no_gradient():
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 1, 2), requires_grad=True)
    y = torch.tensor([[[0, 1]], [[0, 1]]])
    scale = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.float32)
    params = dict(positive_weight=2, edge_gain=0, radius=1)
    base = union_loss(x, y, **params)
    control = union_loss(x, y, modulation=torch.ones_like(x), **params)
    assert all(torch.equal(a, b) for a, b in zip(base, control, strict=True))
    bce, dice = union_loss(x, y, modulation=scale, **params)
    assert torch.equal(dice, base[1])
    bce.backward()
    assert x.grad.flatten().tolist() == pytest.approx([0.05, -0.20, 0.15, -0.40])
    for weights, edge in ((scale, 1), (scale[:1], 0), (x, 0)):
        with pytest.raises(ConfigError, match="附加权重"):
            union_loss(x, y, modulation=weights, **(params | {"edge_gain": edge}))

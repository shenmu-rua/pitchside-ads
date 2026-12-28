"""合成二值几何、缩放边界、配对梯度及计数，不访问发布数据。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.train.board_optim import union_loss
from pitchside_ads.train.board_refinement import RefinementObjective, fragment_mask, geometry


def test_area_and_radius_round_independently():
    assert geometry(960) == (512, 5)
    assert geometry(1536) == (1311, 8)
    assert geometry(1920) == (2048, 10)
    assert geometry(96) == (6, 1)
    with pytest.raises(ConfigError, match="长边"):
        geometry(True)


def test_selection_includes_diagonal_pixels_and_protects_other_foreground():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    x = np.zeros((92, 160), np.uint8)
    x[0:16, 0:16] = 1
    x[16:32, 16:32] = 1  # 对角相接，总面积恰好 512
    x[35:43, 17:81] = 1  # 独立细长条，距选中块不到 5 像素
    x[56:72, 70:102] = 1
    x[56, 70] = 0  # 面积差一个像素
    x[60:80, 103:113] = 1
    x[76:91, 0:60] = 1  # 宽恰为高的 4 倍
    original = x.copy()
    region, n = fragment_mask(x, 960)
    np.testing.assert_array_equal(x, original)
    assert n == 1
    assert region[0, 0] and region[31, 31] and region[36, 36] == 0
    assert region[34, 36] and not region[34, 37]
    assert not region[35:43, 17:81].any() and not region[50:].any()
    assert not fragment_mask(np.zeros_like(x), 960)[0].any()
    for bad in (x + 1, x.astype(bool), x[0], x[:0]):
        with pytest.raises(ConfigError, match="二值"):
            fragment_mask(bad, 960)


def _args(a, b):
    return dict(imgsz=960, positive_weight=2, radius_px=4, fragment_gain=a, background_gain=b)


@pytest.mark.parametrize(("a", "b"), [(0, 0), (2, 0), (0, 4), (2, 4)])
def test_loss_matches_hand_gradient_with_fixed_modulation(a, b):
    torch = pytest.importorskip("torch")
    x = torch.tensor([[[-3.0, 2.0, 4.0, 0.0]], [[-1.0, -2.0, 3.0, -4.0]]], requires_grad=True)
    y = torch.tensor([[[0, 1, 0, 0]], [[1, 0, 1, 1]]], dtype=torch.uint8)
    c = torch.tensor([[[1, 1, 0, 0]], [[1, 0, 0, 0]]], dtype=torch.uint8)
    objective = RefinementObjective(_args(a, b))
    loss, dice = objective.loss(x, y, c if a else None)
    base = union_loss(x, y, positive_weight=2, edge_gain=0, radius=4)
    assert dice.item() == base[1].item()
    if not a and not b:
        assert loss.item() == base[0].item()
    loss.backward()
    prob = x.detach().sigmoid()
    weight = 1.0 + a * c.float() + b * prob**2 * (y == 0)
    torch.testing.assert_close(x.grad, (prob - y) * (1 + y) * weight / weight.sum())
    details = objective.evidence()["refinement"]
    assert details["background_pixels"] == (4 if b else 0)
    assert details["background_at_half"] == (2 if b else 0)
    assert details["background_steps"] == int(bool(b))
    with pytest.raises(ConfigError, match="开关"):
        objective.loss(x, y, None if a else c)


def test_actual_fragment_counts_and_empty_step():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    obj = RefinementObjective(_args(2, 4))
    x = torch.zeros(2, 48, 48, requires_grad=True)
    y = torch.zeros_like(x, dtype=torch.uint8)
    v = obj.prepare(y.numpy(), x.device)
    assert not v.any()
    obj.loss(x, y, v)
    y[0, 12:36, 12:36] = 1
    v = obj.prepare(y.numpy(), x.device)
    assert v.sum() == 34**2
    sum(obj.loss(x, y, v)).backward()
    assert torch.isfinite(x.grad).all()
    evidence = obj.evidence()["refinement"]
    assert evidence["steps"] == 2
    assert evidence["fragments"] == evidence["fragment_steps"] == 1
    assert evidence["region_pixels"] == 34**2
    assert evidence["background_pixels"] == evidence["background_at_half"] == 4 * 48**2 - 24**2

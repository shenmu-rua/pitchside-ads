"""稠密栏面网络、权重封装与概率几何。用安装包中的空架构，测试不下载权重。"""

from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models.board_union import (
    ARCH,
    PHASE_ARCH,
    build_network,
    expand_projection,
    load_network,
    probability_map,
)
from pitchside_ads.models.predictor import PREDICTORS, load_predictor


def _entry(tmp_path, **kwargs):
    card = dict(task="segment", classes=["board"], arch=ARCH, imgsz=64, predictor="board-union")
    return SimpleNamespace(card=SimpleNamespace(**(card | kwargs)), weights=tmp_path / "best.pt")


def test_registered_contract(tmp_path):
    assert PREDICTORS.entry("board-union").meta["mask_kind"] == "probability"
    cls = PREDICTORS.get("board-union")
    assert cls(_entry(tmp_path)).network is None
    for entry in (
        _entry(tmp_path, classes=["logo"]),
        _entry(tmp_path, task="detect"),
        _entry(tmp_path, arch="other"),
    ):
        with pytest.raises(ConfigError, match="模型卡"):
            cls(entry)
    for args in (dict(conf=1.1), dict(imgsz=96)):
        with pytest.raises(ConfigError, match="阈值"):
            cls(_entry(tmp_path), **args)


def test_network_backward_and_weights_only(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    np = pytest.importorskip("numpy")
    entry = _entry(tmp_path)
    model = build_network()
    x = torch.rand(2, 3, 64, 96)
    logits = model(x)
    assert logits.shape == (2, 64, 96)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.rand_like(logits))
    loss.backward()
    for layer in (model.encoder[0], model.encoder[16], model.p2, model.p1, model.detail):
        grad = next(layer.parameters()).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    state = {
        "arch": ARCH,
        "task": "segment",
        "classes": ["board"],
        "args": {"imgsz": 64},
        "model": model.state_dict(),
    }
    torch.save(state, entry.weights)
    predictor = load_predictor(entry, device="cpu")
    image = Image.new("RGB", (97, 51), "green")
    expected = probability_map(model.eval(), np.asarray(image), 64, "cpu")
    np.testing.assert_array_equal(predictor.predict_probabilities(image), expected)
    assert predictor.mask_device == "cpu"
    assert expected.shape == (51, 97)
    image.save(tmp_path / "sample.png")
    np.testing.assert_array_equal(
        predictor.predict_probabilities(tmp_path / "sample.png"), expected
    )


def test_reject_incompatible_weights(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "invalid.pt"
    for obj in (
        [1],
        dict(arch=ARCH, task="obb", classes=["board"], args={"imgsz": 64}, model={}),
        {"task": "segment"},
    ):
        torch.save(obj, path)
        with pytest.raises(ConfigError, match="结构版本"):
            load_network(path, "cpu")
    pytest.importorskip("ultralytics")
    with pytest.raises(ConfigError, match="缺少"):
        build_network(tmp_path / "absent.pt")


@pytest.mark.parametrize("shape", [(35, 64), (64, 35), (1, 17), (29, 17)])
def test_probability_unpadding_no_border_leakage(shape):
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    def red_channel(x):
        assert x.shape[2] % 32 == x.shape[3] % 32 == 0
        return x[:, 0] * 20 - 10

    image = np.zeros((*shape, 3), dtype=np.uint8)
    image[..., 0] = 255
    prob = probability_map(red_channel, image, 64, "cpu")
    assert prob.shape == shape and prob.min() > 0.999
    with pytest.raises(ConfigError, match="RGB"):
        probability_map(red_channel, image[:, :, 0], 64, "cpu")
    with pytest.raises(ConfigError, match="非有限"):
        probability_map(lambda x: red_channel(x) * float("nan"), image, 64, "cpu")


def test_display_components_are_exclusive_boxes(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    predictor = PREDICTORS.get("board-union")(_entry(tmp_path))
    field = np.array([[0.5, 0, 0, 0], [0, 0.9, 0, 0.6]], np.float32)
    monkeypatch.setattr(predictor, "predict_probabilities", lambda image: field)
    (rows,) = predictor.predict([Image.new("RGB", (4, 2))])
    assert sorted((r.score, r.box) for r in rows) == [(0.6, (3, 1, 4, 2)), (0.9, (0, 0, 2, 2))]
    assert predictor.predict([]) == []


@pytest.mark.parametrize("case", ["posinf", "neginf", "padding", "width", "batch", "dtype", "none"])
def test_reject_corrupt_logits_before_unpadding_or_sigmoid(case):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    def invalid(x):
        logits = x[:, 0].clone()
        if case == "width":
            return logits[:, :, :-1]
        if case == "batch":
            return logits.repeat(2, 1, 1)
        if case == "dtype":
            return logits.to(torch.int32)
        if case == "none":
            return None
        row = 0 if case == "padding" else 32
        logits[0, row, 0] = float("-inf" if case == "neginf" else "inf")
        return logits

    with pytest.raises(ConfigError, match="输出尺寸错误或含非有限值"):
        probability_map(invalid, np.zeros((35, 64, 3), dtype=np.uint8), 64, "cpu")


def test_phase_migration_keeps_logits_then_learns_independent_offsets(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    model = build_network().eval()
    x = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        expected = model(x)
    count = sum(p.numel() for p in model.parameters())
    state = torch.random.get_rng_state()
    assert expand_projection(model) is model
    assert torch.equal(state, torch.random.get_rng_state())
    assert not model.detail[-1].training
    assert sum(p.numel() for p in model.parameters()) == count + 75
    with pytest.raises(ConfigError, match="单通道"):
        expand_projection(model)
    logits = model(x)
    torch.testing.assert_close(logits, expected, rtol=2e-5, atol=2e-6)
    # 只改变左下角。其余三个相位的末层梯度严格为零。
    logits[:, 1::2, ::2].sum().backward()
    bias = model.detail[-1].bias
    assert bias.grad.tolist() == [0, 0, 2 * 32 * 48, 0]
    with torch.no_grad():
        bias.add_(torch.arange(4, dtype=bias.dtype))
        for i in range(4):
            torch.testing.assert_close(
                model(x)[:, i // 2 :: 2, i % 2 :: 2],
                expected[:, ::2, ::2] + i,
                rtol=2e-5,
                atol=2e-6,
            )
    entry = _entry(tmp_path, arch=PHASE_ARCH)
    payload = dict(
        arch=PHASE_ARCH,
        classes=["board"],
        task="segment",
        model=model.state_dict(),
        args={"imgsz": 64, "phase": True},
    )
    torch.save(payload, entry.weights)
    restored, _ = load_network(entry.weights, "cpu", expected_arch=PHASE_ARCH)
    with torch.no_grad():
        assert torch.equal(restored(x), model(x))
    image = Image.new("RGB", (71, 49), "orange")
    assert load_predictor(entry, device="cpu").predict_probabilities(image).shape == (49, 71)
    with pytest.raises(ConfigError, match="结构版本"):
        load_predictor(_entry(tmp_path), device="cpu").predict_probabilities(image)
    payload["args"]["phase"] = False
    torch.save(payload, entry.weights)
    with pytest.raises(ConfigError, match="结构版本"):
        load_network(entry.weights, "cpu")
    payload["arch"] = ARCH
    torch.save(payload, entry.weights)
    with pytest.raises(ConfigError, match="参数"):
        load_network(entry.weights, "cpu")


def test_context_residual_is_optional_exact_and_trainable():
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    decoder = build_network().eval()
    sample = torch.rand(2, 3, 64, 96)
    state = tuple(decoder.state_dict())
    delta = torch.zeros(2, 64, 4, 6, requires_grad=True)
    base = decoder(sample)
    result = decoder(sample, residual=delta)
    assert torch.equal(base, result)
    assert tuple(decoder.state_dict()) == state
    result.square().mean().backward()
    assert torch.isfinite(delta.grad).all() and delta.grad.abs().sum() > 0
    for wrong in (delta[0], delta[:1], delta[:, :63], delta[:, :, :0], delta.byte()):
        with pytest.raises(ConfigError, match="残差"):
            decoder(sample, residual=wrong)


def test_probability_map_uses_fp32_inside_outer_autocast():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    conv = torch.nn.Conv2d(3, 1, 1).eval()
    x = np.arange(38 * 65 * 3, dtype=np.uint8).reshape(38, 65, 3)

    def infer(batch):
        logits = conv(batch)
        assert logits.dtype == torch.float32
        return logits[:, 0]

    normal = probability_map(infer, x, 96, "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        reduced = probability_map(infer, x, 96, torch.device("cpu"))
        assert torch.is_autocast_enabled("cpu")
    assert np.array_equal(normal, reduced)


@pytest.mark.parametrize("value", [1, 0, "false", None])
def test_hflip_requires_a_boolean(tmp_path, value):
    with pytest.raises(ConfigError, match="hflip"):
        probability_map(None, None, 64, "cpu", hflip=value)
    with pytest.raises(ConfigError, match="hflip"):
        PREDICTORS.get("board-union")(_entry(tmp_path), hflip=value)
    with pytest.raises(ConfigError, match="hflip"):
        PREDICTORS.check_params("board-union", {"hflip": value}, where="参数")


@pytest.mark.parametrize("shape", [(71, 41), (41, 71), (1, 17), (17, 1), (64, 64)])
def test_hflip_matches_two_independent_rgb_passes(shape):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    rgb = np.random.default_rng(987).integers(0, 256, (*shape, 3), dtype=np.uint8)
    rgb.flags.writeable = False
    calls = []

    def asymmetric(x):
        assert x.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
        assert x.shape[0] == 1 and not torch.is_grad_enabled()
        calls.append(x.shape)
        return x[:, 0] * 7 - 3 + torch.linspace(-2, 1, x.shape[-1])

    orig = probability_map(asymmetric, rgb, 64, "cpu")
    assert len(calls) == 1
    mirror = np.ascontiguousarray(rgb[:, ::-1])
    other = probability_map(asymmetric, mirror, 64, "cpu")
    expected = (orig + other[:, ::-1]) / 2
    calls.clear()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = probability_map(asymmetric, rgb, 64, "cpu", hflip=True)
        assert torch.is_autocast_enabled("cpu")
    assert len(calls) == 2 and calls[0] == calls[1]
    assert actual.shape == shape and actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        actual, probability_map(asymmetric, mirror, 64, "cpu", hflip=True)[:, ::-1]
    )


def test_hflip_rejects_invalid_second_view():
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    calls = 0

    def invalid(x):
        nonlocal calls
        calls += 1
        out = x[:, 0].clone()
        if calls == 2:
            out[0, 0, 0] = float("inf")  # 补边也必须通过检查。
        return out

    with pytest.raises(ConfigError, match="非有限"):
        probability_map(invalid, np.zeros((35, 64, 3), np.uint8), 64, "cpu", hflip=True)
    assert calls == 2


@pytest.mark.parametrize(("name", "arch"), [("board-union", ARCH), ("board-context", PHASE_ARCH)])
def test_hflip_predictor_reuses_one_network_and_thresholds_once(tmp_path, monkeypatch, name, arch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pytest.importorskip("ultralytics")
    loads, forwards = [], []

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            forwards.append(x.shape)
            return torch.full_like(x[:, 0], 100 if len(forwards) % 2 else -100)

    def loader(path, device, *, expected_arch):
        loads.append((path, device, expected_arch))
        return Network().eval(), {"imgsz": 64}

    entry = _entry(tmp_path, predictor=name, arch=arch)
    monkeypatch.setattr(PREDICTORS.get(name), "loader", staticmethod(loader))
    predictor = load_predictor(entry, device="cpu", hflip=True, conf=0.5)
    assert not loads
    image = Image.new("RGB", (41, 71))
    path = tmp_path / "view.png"
    image.save(path)
    np.testing.assert_array_equal(
        predictor.predict_probabilities(path), np.full((71, 41), 0.5, np.float32)
    )
    ((det,),) = predictor.predict([image])
    assert det.score == 0.5 and det.box == (0, 0, 41, 71)
    assert loads == [(entry.weights, torch.device("cpu"), arch)] and len(forwards) == 4

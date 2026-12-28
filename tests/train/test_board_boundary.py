"""足球广告栏分割损失的合成 CPU 测试，无网络下载、真实图像或优化步骤。"""

import math
from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.train.board_boundary import (
    BoundaryHook,
    BoundarySpec,
    make_criterion,
    signals,
    weight_map,
    weighted_instance_loss,
)

OFF = BoundarySpec(0.0, 0.0, 4, 32)
EDGE = BoundarySpec(1.0, 0.0, 4, 32)
FULL = BoundarySpec(1.0, 1.0, 4, 32)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("edge_gain", -1),
        ("gap_gain", float("nan")),
        ("edge_gain", float("inf")),
        ("gap_gain", True),
        ("radius_px", 0),
        ("span_px", 3.5),
        ("radius_px", False),
    ],
)
def test_invalid_parameters(key, value):
    with pytest.raises(ConfigError, match=key):
        BoundarySpec(**{key: value})


def test_preflight_is_opt_in_and_reports_all_problems():
    job = SimpleNamespace(
        task="detect",
        classes=("person",),
        framework={
            "mask_ratio": 0,
            "compile": True,
            "multi_scale": 0.1,
            "device": "0,1",
            "resume": True,
        },
    )
    assert BoundarySpec().preflight(job) == []
    issues = FULL.preflight(job)
    for problem in ("board", "mask_ratio", "compile", "multi_scale", "单设备", "resume"):
        assert any(problem in issue for issue in issues)
    job.task, job.classes, job.framework = "segment", ("board",), {"device": 0, "mask_ratio": 4}
    assert FULL.preflight(job) == []
    assert FULL.grid(4) == (1, 8)
    assert FULL.grid(2) == (2, 16)


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    """只有实际框架测试才需要可选的训练依赖。"""
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp("synthetic-board")
        patch.setenv("YOLO_CONFIG_DIR", str(root))
        patch.setenv("MPLCONFIGDIR", str(root / "mpl"))
        patch.setenv("YOLO_OFFLINE", "true")
        torch = pytest.importorskip("torch")
        pytest.importorskip("ultralytics")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(3407)
                yield torch
        finally:
            torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def model(cpu):
    from ultralytics.nn.tasks import SegmentationModel

    net = SegmentationModel("yolo11n-seg.yaml", nc=1, verbose=False)
    net.args = SimpleNamespace(
        box=7.5,
        cls=0.5,
        dfl=1.5,
        overlap_mask=True,
        mask_ratio=4,
        task="segment",
        compile=False,
        multi_scale=0.0,
    )
    return net


def geometry(torch, ratio, overlap, empty, dtype):
    """合成三张 96×128 图，中间一张空图。首图两处标注，末图一处标注。"""
    h, w = 96 // ratio, 128 // ratio
    masks = torch.zeros((3, h, w))
    xyxy = [(8, 20, 88, 52), (92, 24, 120, 48), (16, 48, 120, 80)]
    labels = []
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        masks[i, y1 // ratio : y2 // ratio, x1 // ratio : x2 // ratio] = 1
        labels.append(((x1 + x2) / 256, (y1 + y2) / 192, (x2 - x1) / 128, (y2 - y1) / 96))
    masks[0, 20 // ratio : 40 // ratio, 40 // ratio : 52 // ratio] = 0
    masks[2, 64 // ratio : 80 // ratio, 88 // ratio : 96 // ratio] = 0
    if overlap:
        masks = torch.stack((masks[0] + 2 * masks[1], torch.zeros_like(masks[1]), masks[2]))
    count = 0 if empty else 3
    batch = {
        "masks": (masks * 0 if overlap else masks[:0]) if empty else masks,
        "batch_idx": torch.tensor([0, 0, 2])[:count],
        "cls": torch.zeros(count, 1),
        "bboxes": torch.tensor(labels)[:count],
    }
    features = [torch.zeros(3, 1, 96 // s, 128 // s, dtype=dtype) for s in [8, 16, 32]]
    n = sum(f.shape[2] * f.shape[3] for f in features)
    rng = torch.Generator().manual_seed(3407)

    def sample(*shape):
        return torch.randn(shape, generator=rng).to(dtype)

    boxes = sample(3, 4, 16, n)
    boxes[:, :, 2, :] += 4
    preds = {
        "boxes": boxes.flatten(1, 2),
        "scores": sample(3, 1, n),
        "feats": features,
        "mask_coefficient": sample(3, 32, n),
        "proto": sample(3, 32, 24, 32),
    }
    return preds, batch


def evaluate(torch, criterion, preds, batch, dtype, no_grad=False):
    keys = ("boxes", "scores", "mask_coefficient", "proto")
    x = {**preds, **{k: preds[k].clone().requires_grad_() for k in keys}}
    with (
        torch.set_grad_enabled(not no_grad),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16),
    ):
        losses, items = criterion(x, batch)
        assert tuple(items) == ("box_loss", "seg_loss", "cls_loss", "dfl_loss", "sem_loss")
        assert losses.shape == (5,) and torch.isfinite(losses).all()
        if no_grad:
            return losses.detach()
        total = losses.sum()
    grads = torch.autograd.grad(total, tuple(x[k] for k in keys))
    assert all(torch.isfinite(g).all() for g in grads)
    return losses.detach(), [g.detach() for g in grads]


@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_only_mask_training_gradient_changes(cpu, model, ratio, overlap, bf16, empty):
    from ultralytics.utils.loss import v8SegmentationLoss

    torch = cpu
    dtype = torch.bfloat16 if bf16 else torch.float32

    class UnweightedKernel(v8SegmentationLoss):
        """绕过零系数快速路径，独立检查加权内核在权重全为 1 时与框架一致。"""

        def calculate_segmentation_loss(self, *args):
            return weighted_instance_loss(
                OFF, self.hyp.mask_ratio, self.overlap, *args, max_pixels=2048
            )

    model.args.mask_ratio, model.args.overlap_mask = ratio, overlap
    preds, batch = geometry(torch, ratio, overlap, empty, dtype)
    native = model.init_criterion()
    assert type(native) is v8SegmentationLoss
    base, g = evaluate(torch, native, preds, batch, dtype)
    disabled, g0 = evaluate(torch, make_criterion(model, OFF), preds, batch, dtype)
    assert torch.equal(base, disabled) and all(
        torch.equal(a, b) for a, b in zip(g, g0, strict=True)
    )
    pure, gb = evaluate(torch, UnweightedKernel(model), preds, batch, dtype)
    weighted = make_criterion(model, FULL)
    enabled, gw = evaluate(torch, weighted, preds, batch, dtype)
    ordinary, _ = evaluate(torch, make_criterion(model, EDGE), preds, batch, dtype)
    assert torch.equal(base[[0, 2, 3, 4]], enabled[[0, 2, 3, 4]])
    assert torch.equal(g[0], gw[0]) and torch.equal(g[1], gw[1])
    assert torch.equal(evaluate(torch, weighted, preds, batch, dtype, no_grad=True), base)
    if empty:
        assert weighted.active_batches == 0 and base[1] == enabled[1] == 0
        assert gw[2].count_nonzero() == gw[3].count_nonzero() == 0
    else:
        assert weighted.active_batches == 1 and enabled[1] != ordinary[1]
        assert all(not torch.equal(x, y) for x, y in zip(g[2:], gw[2:], strict=True))
        assert all(t[1].count_nonzero() == 0 for t in gw[2:])
    loss_err = float((pure - base).abs().max())
    grad_err = max(float((x.float() - y.float()).abs().max()) for x, y in zip(g, gb, strict=True))
    assert loss_err < 2e-5, loss_err
    assert grad_err < (0.01 if dtype == torch.bfloat16 else 1e-5), grad_err


def test_hand_checked_pixel_gradients_and_missing_regions(cpu):
    torch = cpu
    visible = torch.zeros(18, 34, dtype=torch.bool)
    visible[5:13, 3:30] = True
    visible[5:10, 15:18] = False
    mask = visible[None].float()
    region = torch.tensor([[3.0, 5.0, 30.0, 13.0]])
    edge, gap = signals(visible, 1, 8)
    w = weight_map(mask, visible, edge + gap, region)
    assert torch.allclose(w.sum(), torch.tensor(216.0))
    proto = torch.zeros(1, 1, 18, 34, requires_grad=True)
    coeff = torch.ones(1, 1, 1, requires_grad=True)

    def value(spec, box=region):
        return weighted_instance_loss(
            spec,
            4,
            True,
            torch.tensor([[True]]),
            mask,
            torch.tensor([[0]]),
            box[None],
            torch.tensor([[0]]),
            proto,
            coeff,
            torch.tensor([18.0, 34.0]),
        )

    result = value(FULL)
    assert torch.allclose(value(OFF), result, atol=1e-6)
    grad = torch.autograd.grad(result, proto)[0][0, 0]
    centre, border, gap_pos, gap_neg, outside = (
        float(grad[i, j]) for i, j in [(9, 8), (5, 7), (7, 14), (7, 15), (0, 0)]
    )
    assert outside == 0 and centre < 0 and gap_pos < 0 < gap_neg
    assert math.isclose(border / centre, 2, rel_tol=1e-6)
    assert math.isclose(gap_pos / centre, 3, rel_tol=1e-6)
    assert math.isclose(gap_neg / centre, -3, rel_tol=1e-6)
    # 始终可导，退化框及无采样点的小框不会产生 NaN。
    for box in [[[1.0, 4.0, 1.0, 6.0]], [[0.2, 0.2, 0.3, 0.3]]]:
        loss = value(FULL, torch.tensor(box))
        assert loss == 0 and torch.autograd.grad(loss, proto)[0].count_nonzero() == 0
    # 贴边的缺失段不能被左右门控当成缺口。
    assert not gap[:, :5].any() and not gap[:, 28:].any()
    # 同框内另一块可见栏面不应收到额外的背景梯度。
    foreign = visible.clone()
    foreign[8, 16] = True
    edge2, gap2 = signals(foreign, 1, 8)
    own = weight_map(mask, foreign, edge2 + gap2, region)
    assert own[0, 8, 16] == own[0, 9, 8]


def test_active_hook_ema_and_standard_checkpoint(cpu, model, tmp_path, monkeypatch):
    from ultralytics import YOLO
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils.loss import v8SegmentationLoss
    from ultralytics.utils.torch_utils import ModelEMA

    torch = cpu
    monkeypatch.setattr(model, "criterion", None, raising=False)
    model.args.mask_ratio, model.args.overlap_mask = 4, True
    model.names = {0: "board"}
    trainer = SimpleNamespace(
        model=model,
        ema=ModelEMA(model),
        world_size=0,
        args=model.args,
        data={"names": {0: "board"}},
    )
    initial = {name: p.data_ptr() for name, p in model.state_dict().items()}
    observer = BoundaryHook(FULL)
    observer(trainer)
    assert not hasattr(trainer.ema.ema, "criterion") or trainer.ema.ema.criterion is None
    assert type(trainer.ema.ema.init_criterion()) is v8SegmentationLoss
    assert initial == {name: p.data_ptr() for name, p in model.state_dict().items()}
    with pytest.raises(ConfigError, match="正样本"):
        observer.evidence(trainer)
    preds, batch = geometry(torch, 4, True, False, torch.float32)
    evaluate(torch, model.criterion, preds, batch, torch.float32)
    info = observer.evidence(trainer)
    assert info["active_batches"] == 1
    # 用合成模型模拟 EMA 在恢复中复制了 criterion 的情况。
    trainer.wdir = tmp_path
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"
    trainer.epoch, trainer.save_period, trainer.metrics = 0, -1, {}
    trainer.best_fitness = trainer.fitness = 0.0
    trainer.stopper = SimpleNamespace(best_fitness=0.0, best_epoch=0)
    trainer.optimizer = SimpleNamespace(state_dict=lambda: {"state": {}, "param_groups": []})
    trainer.scaler = SimpleNamespace(state_dict=dict)
    trainer.read_results_csv = dict
    trainer.ema = ModelEMA(trainer.model)
    assert getattr(trainer.ema.ema.criterion, "active_batches", 0) == 1
    assert BaseTrainer.save_model(trainer)
    assert trainer.last.stat().st_size == trainer.best.stat().st_size > 0
    loaded = YOLO(str(trainer.best))
    assert type(loaded.model) is SegmentationModel and loaded.model.criterion is None
    assert loaded.task == "segment" and loaded.names == {0: "board"}
    source, restored = trainer.model.state_dict(), loaded.model.state_dict()
    assert source.keys() == restored.keys()
    for key, value in source.items():
        reference = value.half().float() if torch.is_floating_point(value) else value
        assert torch.equal(reference, restored[key]), key
    trainer.model.criterion = None
    with pytest.raises(ConfigError, match="丢失"):
        observer.evidence(trainer)


@pytest.mark.parametrize("overlap", [True, False])
def test_cropped_loss_matches_full_grid_with_neighbors_and_fractional_boxes(cpu, overlap):
    """第二个实例在目标框外，仍应决定左边缘的缺口。分块不能改变数值。"""
    import torch.nn.functional as functional

    torch = cpu
    h, w = 24, 48
    mask = torch.zeros(2, h, w)
    mask[0, 9:16, 12:36] = 1
    mask[1, 8:17, 3:10] = 1
    union = mask.bool().any(0)
    labels = (mask[0] + 2 * mask[1])[None] if overlap else mask
    boxes = torch.tensor([[11.75, 8.25, 35.3, 16.05]]).expand(3, 4)
    rng = torch.Generator().manual_seed(17)
    proto = torch.randn(1, 4, h, w, generator=rng, requires_grad=True)
    coeff = torch.randn(1, 3, 4, generator=rng, requires_grad=True)
    actual = weighted_instance_loss(
        FULL,
        4,
        overlap,
        torch.ones(1, 3, dtype=torch.bool),
        labels,
        torch.zeros(1, 3, dtype=torch.long),
        boxes[None],
        torch.zeros(2, 1),
        proto,
        coeff,
        torch.tensor([h, w]),
        max_pixels=100,
    )
    gt = mask[0].expand(3, h, w)
    edge, gap = signals(union, 1, 8)
    assert gap[11, 12] == 1
    weights = weight_map(gt, union, edge + gap, boxes)
    logits = (coeff[0] @ proto[0].flatten(1)).reshape_as(gt)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    full = functional.binary_cross_entropy_with_logits(logits, gt, weight=weights, reduction="none")
    expected = (full.sum((1, 2)) / area).mean()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    gradients = torch.autograd.grad(actual, (proto, coeff))
    reference = torch.autograd.grad(expected, (proto, coeff))
    for got, wanted in zip(gradients, reference, strict=True):
        torch.testing.assert_close(got, wanted, rtol=1e-5, atol=1e-6)


def test_registered_boundary_preset_is_opt_in():
    from pathlib import Path

    from pitchside_ads.common.fileio import read_yaml
    from pitchside_ads.train.registry import TRAINERS

    root = Path(__file__).resolve().parents[2]
    recipe = read_yaml(root / "configs/train/football-board-sn-boundary.yaml")
    trainer = TRAINERS.get("ultralytics")
    args = TRAINERS.check_params("ultralytics", recipe["trainer"]["params"], where="boundary")
    assert not trainer().boundary.enabled
    active = trainer(**args)
    assert active.boundary == BoundarySpec(1, 1, 4, 32)
    assert active.input_files()["board_boundary"].is_file()

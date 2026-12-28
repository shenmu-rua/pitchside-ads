"""训练附图子窗。所有图像和标签均在内存合成，不读数据集或权重。"""

from __future__ import annotations

import random
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if find_spec("ultralytics") is None:
    pytest.skip("未安装训练依赖", allow_module_level=True)
else:
    import cv2
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.augment import Format
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils.instance import Instances
    from ultralytics.utils.ops import resample_segments, segments2boxes

    from pitchside_ads.train.logo_strip import LogoStripTrainer
    from pitchside_ads.train.logo_window import DonorWindow, LogoWindowTrainer, _splits


def _sample(centers=(70, 250), side=72, angle=8.0, height=80):
    w, h = 320, height
    image = np.zeros((h, w, 3), dtype=np.uint8)
    polys = []
    for i, x in enumerate(centers):
        points = cv2.boxPoints(((x, h / 2), (side, 26), angle))
        cv2.fillConvexPoly(image, np.rint(points).astype(np.int32), (160 + i * 30,) * 3)
        polys.append(points / np.asarray([w, h], dtype=np.float32))
    if polys:
        boxes = segments2boxes(polys)
        segs = np.stack(resample_segments(polys, n=100))
    else:
        boxes, segs = np.empty((0, 4), "f"), np.empty((0, 100, 2), "f")
    return dict(
        img=image,
        im_file="synthetic.png",
        cls=np.arange(len(centers), dtype=np.float32)[:, None],
        instances=Instances(boxes, segs, bbox_format="xywh", normalized=True),
        resized_shape=(h, w),
        ori_shape=(h // 2, w // 2),
        ratio_pad=(2.0, 2.0),
    )


@pytest.mark.parametrize("angle", [-8.0, 0.0, 13.0])
def test_complete_windows_preserve_pixels_and_geometry(angle):
    src = _sample(angle=angle)
    raw = src["img"].copy()
    pts = src["instances"].segments.copy()
    op = DonorWindow(42)
    seen = set()
    for _ in range(48):
        out = op(src)
        if out is src:
            continue
        assert len(out["cls"]) == len(out["instances"]) == 1
        side = int(out["cls"][0, 0])
        seen.add(side)
        assert out["img"].shape == (160, 320, 3)
        assert out["resized_shape"] == (160, 320)
        assert "ratio_pad" not in out
        assert not np.shares_memory(out["img"], src["img"])
        assert not np.shares_memory(out["instances"].segments, src["instances"].segments)
        assert out["img"][:, :, 0].max() == 160 + side * 30
        quad = out["instances"].segments[0]
        np.testing.assert_allclose(quad * [0.5, 1] + [side / 2, 0], pts[side], atol=1e-6)
        bounds = np.concatenate((quad.min(0), quad.max(0)))
        np.testing.assert_allclose(out["instances"].bboxes[0], bounds)
        mask = np.zeros((160, 320), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(quad * [320, 160]).astype(np.int32), 1)
        pix = out["img"][:, :, 0] >= 80
        assert np.logical_and(mask, pix).sum() / np.logical_or(mask, pix).sum() > 0.93
    assert seen == {0, 1}
    np.testing.assert_array_equal(raw, src["img"])
    np.testing.assert_array_equal(pts, src["instances"].segments)
    data = op.evidence()
    assert 0 < data["applied"] < data["eligible"] == data["seen"] == 48
    assert data["applied"] == data["left"] + data["right"] == data["excluded_boxes"]
    assert data["input_boxes"] == data["kept_boxes"] + data["excluded_boxes"]
    assert data["min_zoom"] == data["max_zoom"] == 2
    assert data["min_guard_px"] >= 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"centers": ()},
        {"centers": (160,)},
        {"centers": (130, 190)},
        {"centers": (122, 198), "angle": 0.0},  # 原生空隙 2 像素，双方各留 2 像素不够
        {"centers": (25, 70), "side": 22},
        {"height": 180},
    ],
)
def test_invalid_split_returns_same_item(kwargs):
    item = _sample(**kwargs)
    op = DonorWindow(42)
    assert op(item) is item
    assert op.seen == 1 and op.applied == op.eligible == 0
    with pytest.raises(ValueError, match="没有生效"):
        op.evidence()


def test_cut_does_not_ignore_box_spanning_an_apparent_gap():
    src = _sample((40, 160, 280), side=50, angle=0.0)
    inst = src["instances"]
    assert len(_splits(inst, src["ori_shape"], src["resized_shape"])) == 2
    inst.segments[1, :, 0] = (inst.segments[1, :, 0] - 0.5) * 4.5 + 0.5
    assert not _splits(inst, src["ori_shape"], src["resized_shape"])
    inst.normalized = False
    with pytest.raises(ValueError, match="归一化"):
        DonorWindow(42)(src)


def test_independent_replay_does_not_shift_main_random_stream():
    item = _sample((40, 160, 280), side=46)
    state = random.getstate()
    first, second = DonorWindow(2026), DonorWindow(2026)
    assert first.rng.getstate() != random.Random(2026).getstate()
    for _ in range(64):
        left, right = first(item), second(item)
        np.testing.assert_array_equal(left["img"], right["img"])
        np.testing.assert_array_equal(left["instances"].segments, right["instances"].segments)
    assert first.evidence() == second.evidence()
    assert random.getstate() == state


class _Training:
    cache = "ram"
    use_obb, use_segments, use_keypoints = True, False, False
    rect, augment, imgsz, format_class = False, True, 320, Format
    build_transforms = YOLODataset.build_transforms
    close_mosaic = YOLODataset.close_mosaic

    def __init__(self):
        self.data = {}
        self.labels = [{"cls": np.zeros((2, 1))} for _ in range(4)]
        self.reads = []

    def __len__(self):
        return len(self.labels)

    def get_image_and_label(self, i):
        self.reads.append(i)
        return _sample()


def _trainer(cls, **overrides):
    trainer = object.__new__(cls)
    trainer.world_size = 1
    cfg = dict(task="obb", imgsz=320, degrees=20.0, workers=0, epochs=14, close_mosaic=10, seed=42)
    trainer.args = get_cfg(overrides={**cfg, **overrides})
    ds = _Training()
    ds.transforms = ds.build_transforms(trainer.args)
    sentinel = object()
    val = SimpleNamespace(transforms=sentinel)
    with patch.object(OBBTrainer, "build_dataset", side_effect=[val, ds]):
        assert trainer.build_dataset("dummy", mode="val").transforms is sentinel
        assert trainer.build_dataset("dummy", mode="train") is ds
    trainer.train_loader = SimpleNamespace(dataset=ds)
    return trainer, ds


def test_only_three_donors_change_and_last_ten_epochs_are_identical():
    trainer, ds = _trainer(LogoWindowTrainer)
    control, base = _trainer(LogoStripTrainer)
    state = random.getstate()
    try:
        for i in range(16):
            random.seed(i)
            result = ds.transforms[0](_sample())
            after = random.getstate()
            random.seed(i)
            base.transforms[0](_sample())
            assert random.getstate() == after
            assert result["cls"][:2].ravel().tolist() == [0, 1]
            assert trainer.window.seen == (i + 1) * 3
        assert ds.reads == base.reads
        trainer._close_dataloader_mosaic()
        control._close_dataloader_mosaic()
        assert ds.transforms[0].mosaic.p == 0.0
        assert ds.transforms[0].mosaic.pre_transform is None
        for i in range(40):
            random.seed(100 + i)
            result = ds.transforms[0](_sample())
            random.seed(100 + i)
            original = base.transforms[0](_sample())
            np.testing.assert_array_equal(result["img"], original["img"])
            np.testing.assert_array_equal(
                result["instances"].segments, original["instances"].segments
            )
            np.testing.assert_array_equal(result["cls"], original["cls"])
        data = trainer.window_evidence()
        strip = trainer.strip_evidence()
        assert data["train_boxes"] == 8 and data["single_donors"] == 0
        assert data["seen"] == len(ds.reads) == 48 and data["applied"] > 0
        assert data["kept_boxes"] + 32 == strip["phases"][0]["boxes"]
        assert strip["phases"][1]["boxes"] == 80
        assert strip["filtered"] == 0
        trainer.window.seen += 1
        with pytest.raises(ValueError, match="单图"):
            trainer.window_evidence()
    finally:
        random.setstate(state)


@pytest.mark.parametrize(
    "overrides", [{"workers": 1}, {"mosaic": 0.5}, {"close_mosaic": 0}, {"compile": True}]
)
def test_incompatible_pipeline_is_rejected(overrides):
    with pytest.raises(ValueError, match="子窗"):
        _trainer(LogoWindowTrainer, **overrides)

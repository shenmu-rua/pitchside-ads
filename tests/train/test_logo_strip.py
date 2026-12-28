"""合成图回归测试。只在内存中构造样本，无需权重或真实数据。"""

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
    from ultralytics.data.augment import Format, Mosaic, RandomPerspective
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils.instance import Instances
    from ultralytics.utils.ops import (
        resample_segments,
        segments2boxes,
        xywhr2xyxyxyxy,
        xyxyxyxy2xywhr,
    )

    from pitchside_ads.train.logo_strip import (
        LogoStripTrainer,
        StripTransform,
        _fit,
        _install,
        _stack,
    )


def _sample(i: int, empty: bool = False) -> dict:
    w, h = 320 - 16 * i, 60 + 30 * i
    image = np.zeros((h, w, 3), dtype=np.uint8)
    center = (w / 2, h / 2)
    quad = cv2.boxPoints((center, (w - 20, 28 + 4 * i), 4.0 + i))
    cv2.fillConvexPoly(image, np.round(quad).astype(np.int32), (220 + i,) * 3)
    normalized = quad / np.array([w, h], dtype=np.float32)
    if empty:
        image.fill(0)
        boxes = np.empty((0, 4), dtype=np.float32)
        segments = np.empty((0, 100, 2), dtype=np.float32)
        cls = np.empty((0, 1), dtype=np.float32)
    else:
        boxes = segments2boxes([normalized])
        segments = np.stack(resample_segments([normalized], n=100))
        cls = np.array([[i]], dtype=np.float32)
    return dict(
        img=image,
        cls=cls,
        instances=Instances(boxes, segments, bbox_format="xywh", normalized=True),
        resized_shape=(h, w),
        ori_shape=(h, w),
        im_file=f"train_{i}.png",
    )


class _Train:
    cache = "ram"
    use_obb, use_segments, use_keypoints = True, False, False
    rect, augment, imgsz, format_class = False, True, 320, Format
    build_transforms = YOLODataset.build_transforms
    close_mosaic = YOLODataset.close_mosaic

    def __init__(self):
        self.data = {}
        self.lookups = []

    def __len__(self):
        return 4

    def get_image_and_label(self, index):
        self.lookups.append(index)
        return _sample(index)


def _transform(ds):
    mosaic = Mosaic(ds, imgsz=320, p=1.0)
    mosaic.get_indexes = lambda: [1, 2, 3]
    affine = RandomPerspective(
        degrees=20, translate=0.1, scale=0.5, size=(320, 320), preserve_obb=True
    )
    return StripTransform(mosaic, affine)


def test_scaled_rotated_pixels_follow_labels_and_keep_all_corners():
    ds = _Train()
    transform = _transform(ds)
    for seed in range(64):
        random.seed(seed)
        result = transform(_sample(0))
        assert result["img"].shape == (320, 320, 3)
        assert result["cls"].ravel().tolist() == [0, 1, 2, 3]
        points = result["instances"].segments
        assert points.min() >= 7.999 and points.max() <= 312.001
        converted = xyxyxyxy2xywhr(points)
        corners = xywhr2xyxyxyxy(converted)
        assert corners.min() >= 8.0 and corners.max() <= 312.0
        for i, (x, y, w, h, _) in enumerate(converted):
            assert result["img"][round(y), round(x), 0] == 220 + i
            assert w / h == pytest.approx((300 - 16 * i) / (28 + 4 * i), rel=1e-4)
        offsets = np.rad2deg(converted[:, 4]) - np.arange(4)
        assert np.ptp(offsets) < 0.001
    assert ds.lookups == [1, 2, 3] * 64


def test_deterministic_and_empty_inputs():
    ds = _Train()
    transform = _transform(ds)
    random.seed(42)
    result = transform(_sample(0))
    random.seed(42)
    replay = transform(_sample(0))
    np.testing.assert_array_equal(result["img"], replay["img"])
    np.testing.assert_array_equal(result["instances"].segments, replay["instances"].segments)
    bundle = _stack([_sample(0, empty=True), _sample(1)])
    assert len(bundle["instances"]) == 1
    blank = _sample(0, empty=True)
    params = transform.affine.get_params(blank)
    previous = params["M"].copy()
    _fit(params, blank["instances"])
    np.testing.assert_array_equal(previous, params["M"])


def test_install_train_only_and_close_mosaic_keeps_single_image_guard():
    ds = _Train()
    trainer = object.__new__(LogoStripTrainer)
    trainer.args = get_cfg(overrides=dict(task="obb", imgsz=320, degrees=20.0))
    ds.transforms = ds.build_transforms(trainer.args)
    val = SimpleNamespace(transforms=object())
    previous = val.transforms
    with patch.object(OBBTrainer, "build_dataset", side_effect=[val, ds]):
        assert trainer.build_dataset("validation", mode="val").transforms is previous
        assert trainer.build_dataset("training", mode="train") is ds
    assert isinstance(ds.transforms[0], StripTransform)
    assert ds.transforms[0].mosaic.p == 1.0
    out = ds.transforms(_sample(0))
    assert tuple(out["img"].shape) == (3, 320, 320)
    assert tuple(out["bboxes"].shape) == (4, 5)
    assert len(ds.lookups) == 3
    trainer.train_loader = SimpleNamespace(dataset=ds)
    trainer._close_dataloader_mosaic()
    assert ds.transforms[0].mosaic.p == 0.0
    for _ in range(24):
        out = ds.transforms(_sample(0))
        assert tuple(out["bboxes"].shape) == (1, 5)
    assert len(ds.lookups) == 3
    assert trainer.args.mosaic == 1.0


def test_final_minimum_area_rectangle_stays_in_margin_after_refit():
    labels = _sample(0)
    # 真实四角点受坐标取整和长边重采样影响，未必严格构成直角。
    q = np.array([[0.03, 0.13], [0.98, 0.34], [0.965, 0.85], [0.02, 0.69]], dtype=np.float32)
    labels["instances"] = Instances(
        segments2boxes([q]),
        np.stack(resample_segments([q], n=100)),
        bbox_format="xywh",
        normalized=True,
    )
    affine = RandomPerspective(degrees=20, size=(320, 320), preserve_obb=True)
    params = affine.get_params(labels)
    params["M"] = np.array([[1.4, -0.2, -55], [0.2, 1.4, 254], [0, 0, 1]], dtype=np.float32)
    params["scale"] = 2**0.5
    _fit(params, labels["instances"])
    result = affine.apply_instances(labels, params)
    boxes = xyxyxyxy2xywhr(result["instances"].segments)
    assert boxes.shape == (1, 5)
    corners = xywhr2xyxyxyxy(boxes)
    assert corners.min() >= 8.0 and corners.max() <= 312.0


def test_impossible_margin_fails_explicitly():
    labels = _sample(0)
    affine = RandomPerspective(size=(320, 320), preserve_obb=True)
    with pytest.raises(ValueError, match="边距"):
        _fit(affine.get_params(labels), labels["instances"], margin=160)


@pytest.mark.parametrize("setting", ["mixup", "cutmix", "copy_paste", "shear", "perspective"])
def test_conflicting_geometry_is_rejected(setting):
    ds = _Train()
    args = get_cfg(overrides={setting: 0.001})
    with pytest.raises(ValueError, match="不兼容"):
        _install(ds, args)


@pytest.mark.parametrize("setting", ["rect", "use_obb", "augment"])
def test_reject_nontraining_or_wrong_task(setting):
    ds = _Train()
    setattr(ds, setting, not getattr(ds, setting))
    with pytest.raises(ValueError, match="OBB"):
        _install(ds, get_cfg())


def test_transform_evidence_is_not_just_a_flag():
    trainer = object.__new__(LogoStripTrainer)
    stage = _transform(_Train())
    trainer.strip_history = [stage]
    with pytest.raises(ValueError, match="没有生效"):
        trainer.strip_evidence()
    stage(_sample(0))
    data = trainer.strip_evidence()
    assert data["boxes"] == 4 and data["stacked"] == data["outputs"] == 1
    assert data["min_margin"] >= 8 and data["min_side"] > 2
    assert data["phases"] == [{"outputs": 1, "stacked": 1, "boxes": 4, "filtered": 0}]
    margin = stage.min_margin
    stage.min_margin = 7.5
    with pytest.raises(ValueError, match="边距"):
        trainer.strip_evidence()
    stage.min_margin = margin
    stage.filtered += 1
    with pytest.raises(ValueError, match="过滤"):
        trainer.strip_evidence()


def test_registered_geometry_only_changes_training():
    from pathlib import Path

    from pitchside_ads.common.fileio import read_yaml
    from pitchside_ads.train.registry import TRAINERS

    recipe = read_yaml(
        Path(__file__).resolve().parents[2] / "configs/train/football-logo-ee-strip.yaml"
    )
    checked = TRAINERS.check_params("ultralytics", recipe["trainer"]["params"], where="strip")
    cls = TRAINERS.get("ultralytics")
    assert not cls().logo_strip
    inst = cls(**checked)
    assert inst.logo_strip and not inst.boundary.enabled
    assert inst.input_files()["logo_strip"].is_file()
    job = SimpleNamespace(
        task="segment",
        classes=("board",),
        data_yaml=Path(__file__),
        framework={**inst.defaults(), "workers": 1, "mixup": 0.1},
    )
    problems = " ".join(inst.preflight(job))
    for message in ("logo", "workers", "mixup"):
        assert message in problems

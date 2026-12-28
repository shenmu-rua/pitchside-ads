"""语义分割训练副本、掩膜几何与随机增强。全部用合成数据，不要求显卡。"""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.errors import AnnotationError, ImageReadError
from pitchside_ads.data.core.manifest import write_split
from pitchside_ads.data.core.model import Split
from pitchside_ads.data.core.version import DatasetVersion
from pitchside_ads.train.board_data import augment, load_frames
from pitchside_ads.train.registry import TrainJob

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def _job(root, assignment=None):
    assignment = assignment if assignment is not None else {"组/样本.png": "train"}
    version = DatasetVersion("mock", "x", root, {"settings": {"task": "segment"}})
    write_split(root / "split.json", Split("fixed", {}, assignment))
    return TrainJob(version, root / "yolo/data.yaml", ("board",))


def _sample(job, rgb, label="", *, sid="组/样本.png", part="train"):
    folder = job.data_yaml.parent / part
    im = folder / "images" / sid
    txt = (folder / "labels" / sid).with_suffix(".txt")
    im.parent.mkdir(parents=True, exist_ok=True)
    txt.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(im)
    if label is not None:
        txt.write_text(label, encoding="utf-8")
    return im, txt


def test_union_keeps_hole_and_overlap(tmp_path):
    job = _job(tmp_path)
    rgb = np.full((64, 64, 3), (250, 50, 13), dtype=np.uint8)
    ring = [
        (1, 1),
        (31, 1),
        (31, 31),
        (1, 31),
        (1, 1),
        (10, 10),
        (10, 20),
        (20, 20),
        (20, 10),
        (10, 10),
        (1, 1),
    ]
    overlap = [(25, 10), (40, 10), (40, 30), (25, 30)]
    rows = ["0 " + " ".join(f"{v / 64:.8f}" for pt in poly for v in pt) for poly in (ring, overlap)]
    _sample(job, rgb, "\n".join(rows))
    [(image, target)] = load_frames(job, "train", 64)
    expected = np.zeros((64, 64), dtype=np.uint8)
    expected[1:32, 1:32] = 1
    expected[11:20, 11:20] = 0
    expected[10:31, 25:41] = 1
    np.testing.assert_array_equal(target, expected)
    np.testing.assert_array_equal(image, rgb)
    assert image.flags.c_contiguous and target.flags.c_contiguous


@pytest.mark.parametrize("h,w", [(13, 29), (29, 13), (5, 40)])
def test_resize_then_asymmetric_padding(tmp_path, h, w):
    job = _job(tmp_path)
    rgb = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    _sample(job, rgb, "0 0 0 1 0 1 0.5 0 0.5\n")
    [(image, target)] = load_frames(job, "train", 47)
    nw, nh = round(w * 47 / max(w, h)), round(h * 47 / max(w, h))
    hh, ww = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
    top, left = (hh - nh) // 2, (ww - nw) // 2
    src = np.zeros((h, w), dtype=np.uint8)
    src[: round(h / 2) + 1] = 1
    want_mask = np.zeros((hh, ww), dtype=np.uint8)
    want_mask[top : top + nh, left : left + nw] = cv2.resize(
        src, (nw, nh), interpolation=cv2.INTER_NEAREST_EXACT
    )
    want_image = np.full((hh, ww, 3), 114, dtype=np.uint8)
    want_image[top : top + nh, left : left + nw] = cv2.resize(
        rgb, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    np.testing.assert_array_equal(target, want_mask)
    np.testing.assert_array_equal(image, want_image)
    assert image.dtype == target.dtype == np.uint8


def test_only_requested_split_and_sorted_ids(tmp_path):
    job = _job(tmp_path, {"z.png": "val", "a.png": "val", "unavailable.png": "train"})
    for sid, value in (("z.png", 42), ("a.png", 10), ("unlisted.png", 200)):
        _sample(job, np.full((32, 32, 3), value, np.uint8), sid=sid, part="val")
    frames = load_frames(job, "val", 32)
    assert [int(im[0, 0, 0]) for im, _ in frames] == [10, 42]
    assert not any(mask.any() for _, mask in frames)


@pytest.mark.parametrize("part", ["test", "valid", "../train", None])
def test_bad_split_rejected_before_job_access(part):
    with pytest.raises(ConfigError, match="分区"):
        load_frames(None, part, 32)


@pytest.mark.parametrize("size", [0, -1, True, 32.0, "32", None])
def test_bad_image_size(size):
    with pytest.raises(ConfigError, match="imgsz"):
        load_frames(None, "train", size)


def test_job_contract_and_empty_split(tmp_path):
    job = _job(tmp_path)
    with pytest.raises(ConfigError, match="没有样本"):
        load_frames(job, "val", 32)
    with pytest.raises(ConfigError, match="board"):
        load_frames(replace(job, classes=("board", "other")), "train", 32)
    other = replace(job.version, info={"settings": {"task": "detect"}})
    with pytest.raises(ConfigError, match="segment"):
        load_frames(replace(job, version=other), "train", 32)


@pytest.mark.parametrize("sid", ["../bad.png", "/bad.png", "C:/bad.png", "bad.txt", "a\\b.png"])
def test_bad_sample_id(tmp_path, sid):
    with pytest.raises(AnnotationError, match="路径"):
        load_frames(_job(tmp_path, {sid: "train"}), "train", 32)


@pytest.mark.parametrize(
    "row",
    [
        "1 0 0 1 0 1 1",
        "0.0 0 0 1 0 1 1",
        "0 0 0 1 0",
        "0 0 0 1 0 1 1 1",
        "0 0 0 1 0 nan 1",
        "0 0 0 1 0 inf 1",
        "0 0 0 1 0 x 1",
        "0 0 0 1 0 1.1 1",
        "0 0 0 1 0 -0.1 1",
        "0 0 0 0.5 0.5 1 1",
    ],
)
def test_bad_label_with_line_number(tmp_path, row):
    job = _job(tmp_path)
    _sample(job, np.zeros((32, 32, 3), dtype=np.uint8), "\n" + row)
    with pytest.raises(AnnotationError, match="第 2 行"):
        load_frames(job, "train", 32)


def test_missing_label_and_corrupt_image(tmp_path):
    job = _job(tmp_path)
    im, _ = _sample(job, np.zeros((32, 32, 3), dtype=np.uint8), None)
    with pytest.raises(AnnotationError, match="标注"):
        load_frames(job, "train", 32)
    im.write_bytes(b"bad")
    with pytest.raises(ImageReadError):
        load_frames(job, "train", 32)


def test_unavailable_fallback_decoder_preserves_image_error(tmp_path, monkeypatch):
    job = _job(tmp_path)
    _sample(job, np.zeros((32, 32, 3), dtype=np.uint8))

    def failed_decoder(path):
        raise ModuleNotFoundError("optional decoder")

    monkeypatch.setattr(Image, "open", failed_decoder)
    with pytest.raises(ImageReadError, match=r"样本\.png"):
        load_frames(job, "train", 32)


def test_optional_dependency_message(tmp_path, monkeypatch):
    job = _job(tmp_path)
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ConfigError, match="OpenCV"):
        load_frames(job, "train", 32)


def test_read_only_cache_paired_reproducible_and_contiguous():
    mask = np.zeros((128, 224), np.uint8)
    mask[30:95, 20:85] = 1
    image = np.repeat(mask[:, :, None] * 255, 3, axis=2)
    image.flags.writeable = mask.flags.writeable = False
    sides = set()
    for seed in range(12):
        rgb, target = augment(image, mask, np.random.default_rng(seed))
        again, same = augment(image, mask, np.random.default_rng(seed))
        np.testing.assert_array_equal(rgb, again)
        np.testing.assert_array_equal(target, same)
        assert rgb.dtype == target.dtype == np.uint8
        assert rgb.flags.c_contiguous and target.flags.c_contiguous
        assert not np.shares_memory(rgb, image) and not np.shares_memory(mask, target)
        assert rgb.shape == image.shape and target.shape == mask.shape
        assert set(np.unique(target)) == {0, 1}
        bright = rgb.mean(axis=2) > 150
        assert np.count_nonzero(bright & target) / np.count_nonzero(bright | target) > 0.97
        sides.add(np.nonzero(target)[1].mean() > image.shape[1] / 2)
    assert sides == {True, False}


def test_augmentation_rejects_bad_arrays_and_rng():
    image = np.zeros((16, 32, 3), np.uint8)
    mask = np.zeros((16, 32), np.uint8)
    with pytest.raises(TypeError, match="Generator"):
        augment(image, mask, None)
    for im, target in (
        (image[:, :, 0], mask),
        (image, mask.T),
        (image.astype(float), mask),
        (image, mask.astype(bool)),
        (image, mask + 2),
        (image[:0], mask[:0]),
    ):
        with pytest.raises(ValueError, match="uint8"):
            augment(im, target, np.random.default_rng(42))


def test_paired_rotation_controls_only_the_angle():
    mask = np.zeros((96, 160), np.uint8)
    mask[19:61, 7:103] = 1
    image = np.repeat(mask[:, :, None] * 255, 3, axis=2)
    a, b, c = (np.random.default_rng(13) for _ in range(3))
    default = augment(image, mask, a)
    control = augment(image, mask, b, degrees=4.0)
    tilted = augment(image, mask, c, degrees=6.0)
    assert a.random() == b.random() == c.random()
    for original, baseline, changed in zip(default, control, tilted, strict=True):
        np.testing.assert_array_equal(original, baseline)
        assert not np.array_equal(baseline, changed)
    for angle in (float("nan"), -1, True, 181):
        with pytest.raises(ValueError, match="旋转"):
            augment(image, mask, a, degrees=angle)

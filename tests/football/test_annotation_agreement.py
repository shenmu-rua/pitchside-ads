"""双人标注一致性只使用测试目录里的独立图片。"""

from __future__ import annotations

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData
from pitchside_ads.football.registry import STAGES


def _read(tmp_path, key, rows, color="gray"):
    root = tmp_path / key
    root.mkdir(exist_ok=True)
    samples = []
    for i, objects in enumerate(rows):
        name = f"{i}.png"
        Image.new("RGB", (40, 28), color).save(root / name)
        status = "unlabeled" if objects is None else "labeled" if objects else "no_objects"
        samples.append(Sample(name, 40, 28, status, objects or ()))
    return SourceData(root, samples)


def _review(name="annotation-agreement", **kwargs):
    return STAGES.get(name)(**STAGES.check_params(name, kwargs, where="test"))


def test_maximum_matching_instead_of_greedy(tmp_path):
    # 左 1 与两个都能配，且更贴近右 1；左 2 只能配右 1。贪心会丢掉一对。
    a = Obj("board", Box(3, 1, 13, 11))
    b = Obj("board", Box(0, 1, 10, 11))
    c = Obj("board", Box(2, 1, 12, 11))
    d = Obj("board", Box(6, 1, 16, 11))
    left = _read(tmp_path, "left", [(a, b)])
    right = _read(tmp_path, "right", [(c, d)])
    assert _review()(left, right)["objects"]["matched"] == 2
    assert _review()(right, left)["objects"]["agreement"] == 1


def test_per_class_duplicates_flags_and_empty_frames(tmp_path):
    a = Obj("board", Box(2, 1, 12, 11))
    logo = Obj("logo", a.box)
    hard = Obj("board", a.box, difficult=True)
    left = _read(tmp_path, "left", [(a, a), (logo,), (), (a,), None])
    right = _read(tmp_path, "right", [(a,), (a,), (), (hard,), (a,)])
    result = _review(max_examples=1)(left, right)
    assert result["compared"] == 4 and result["skipped"] == ["4.png"]
    assert result["same_empty"] == 1 and result["image_agreement"] == 0.25
    assert result["objects"] == {
        "left": 4,
        "right": 3,
        "matched": 1,
        "unmatched": 5,
        "agreement": 2 / 7,
    }
    assert result["per_class"]["logo"]["agreement"] == 0 and result["worst_class"] == "logo"
    assert result["examples"] == [{"sample": "1.png", "unmatched": 2}]


def test_empty_no_object_agreement_is_undefined(tmp_path):
    source = _read(tmp_path, "left", [()])
    result = _review()(source, source)
    assert result["objects"]["agreement"] is None and result["image_agreement"] == 1


def test_source_identity_and_configuration(tmp_path):
    with pytest.raises(ConfigError):
        _review(min_iou=0)
    with pytest.raises(ConfigError):
        _review(max_examples=-1)
    source = _read(tmp_path, "a", [()])
    with pytest.raises(ConfigError, match="字节"):
        _review()(source, _read(tmp_path, "b", [()], "red"))
    with pytest.raises(ConfigError, match="集合"):
        _review()(source, _read(tmp_path, "c", [(), ()]))
    with pytest.raises(ConfigError, match="提交"):
        _review()(source, _read(tmp_path, "d", [None]))


def test_quad_uses_original_geometry(tmp_path):
    pytest.importorskip("cv2")
    box = Box(0, 0, 16, 16)
    a = Obj("logo", box, polygons=((0, 0, 16, 0, 16, 16, 0, 16),))
    b = Obj("logo", box, polygons=((8, 0, 16, 8, 8, 16, 0, 8),))
    left = _read(tmp_path, "a", [(a,)])
    right = _read(tmp_path, "b", [(b,)])
    with pytest.raises(ConfigError, match="降级"):
        _review()(left, right)
    assert _review("quad-agreement", min_iou=0.6)(left, right)["objects"]["matched"] == 0
    assert _review("quad-agreement", min_iou=0.5)(right, left)["objects"]["matched"] == 1
    with pytest.raises(ConfigError, match="四角"):
        _review("quad-agreement")(left, _read(tmp_path, "c", [(Obj("logo", box),)]))


def test_studio_requires_distinct_actors_when_ids_available(tmp_path):
    from types import SimpleNamespace

    source = _read(tmp_path, "a", [()])

    def actor(key):
        return SimpleNamespace(
            images=source.images,
            files=None,
            samples=source.samples,
            decisions={"0.png": {"completed_by": key}},
        )

    with pytest.raises(ConfigError, match="相同人员"):
        _review()(actor("17"), actor("17"))
    assert _review()(actor("17"), actor("18"))["distinct_author_ids"] == 1

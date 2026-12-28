"""仅合成原型初始化归档。基础环境无需安装模型训练依赖。"""

import json
import math
import sys
from hashlib import sha256
from importlib import import_module
from unittest.mock import patch

import pytest

from pitchside_ads.train import prototype_audit as audit


def _record():
    levels = []
    for stride, contrast in ((8, 1.0), (16, 4.0), (32, 8.0)):
        bias = math.log(5 / (640 / stride) ** 2)
        levels.append(
            dict(
                stride=stride,
                locations=19 * (960 // stride) ** 2,
                covered_boxes=30,
                positive=80,
                parameters=129,
                quality_sum=42.5,
                before_sha256=sha256(f"initial-{stride}".encode()).hexdigest(),
                after_sha256=sha256(f"final-{stride}".encode()).hexdigest(),
                before_l2=0.5,
                after_l2=1 / max(math.sqrt(3), contrast),
                delta_l2=0.5,
                before_bias=bias,
                after_bias=bias + 0.125,
                bias_shift=0.125,
                contrast_l2=contrast,
                support_logit_gap=min(1.0, contrast / math.sqrt(3)),
            )
        )
    return dict(
        method="tal-mean-contrast-v1",
        device="cpu",
        pretrained_sha256=audit.PRETRAINED,
        train_fingerprint=audit.TRAIN_FP,
        train_images=19,
        train_boxes=69,
        covered_boxes=69,
        imgsz=960,
        batch=4,
        forward_batches=5,
        backward_batches=0,
        optimizer_steps=0,
        parameters=387,
        seconds=1.25,
        levels=levels,
    )


def _write(folder, record):
    path = folder / "framework" / "logo_prototype.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _verify(
    folder,
    *,
    module=audit,
    enabled=True,
    source="a" * 64,
    version=audit.VERSION,
    pretrained=audit.PRETRAINED,
    train_images=19,
    **runtime,
):
    params = {"model": "yolo11s-obb.pt"}
    if enabled is not None:
        params["logo_prototype"] = enabled
    cfg = dict(dataset=version, trainer=dict(params=params), framework=dict(imgsz=960, batch=4))
    inputs = {"pretrained_sha256": pretrained}
    if source is not None:
        inputs["logo_prototype_sha256"] = source
    args = {
        "task": "obb",
        "imgsz": 960,
        "batch": 4,
        "fraction": 1.0,
        "pretrained": True,
        "resume": False,
    }
    args.update(runtime)
    return module.verify_prototype(folder, cfg, inputs, args, train_images=train_images)


def test_audit_import_and_verify_without_training_dependencies(tmp_path):
    data = _record()
    _write(tmp_path, data)
    # 即使其他测试已导入 torch，也让本次冷导入拒绝训练栈。
    blocked = dict.fromkeys(
        ("torch", "torchvision", "ultralytics", "cv2", "pitchside_ads.train.logo_prototype")
    )
    with (
        patch.dict(sys.modules, blocked),
        patch.object(sys.modules["pitchside_ads.train"], "prototype_audit", audit),
    ):
        sys.modules.pop(audit.__name__, None)
        bare = import_module(audit.__name__)
        assert bare is not audit
        assert _verify(tmp_path, module=bare) == {**data, "source_sha256": "a" * 64}


@pytest.mark.parametrize("enabled", [None, False])
def test_disabled_run_cannot_claim_evidence(tmp_path, enabled):
    assert _verify(tmp_path, enabled=enabled, source=None) is None
    with pytest.raises(ValueError):
        _verify(tmp_path, enabled=enabled)
    _write(tmp_path, _record())
    with pytest.raises(ValueError):
        _verify(tmp_path, enabled=enabled, source=None)


def test_enabled_requires_record(tmp_path):
    with pytest.raises(ValueError):
        _verify(tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        {"enabled": 1},
        {"source": None},
        {"source": "g" * 64},
        {"version": "football-logo-ee@other"},
        {"pretrained": "f" * 64},
        {"train_images": 18},
        {"task": "detect"},
        {"batch": 8},
        {"imgsz": 640},
        {"resume": True},
        {"fraction": 0.5},
    ],
)
def test_mismatched_configuration(tmp_path, bad):
    _write(tmp_path, _record())
    with pytest.raises(ValueError):
        _verify(tmp_path, **bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("method", "other"),
        ("device", "cuda"),
        ("train_images", 18),
        ("train_boxes", 67),
        ("covered_boxes", 68),
        ("forward_batches", 4),
        ("backward_batches", False),
        ("optimizer_steps", 1),
        ("parameters", 390),
        ("train_fingerprint", "fp1:sha256:" + "0" * 64),
        ("pretrained_sha256", "0" * 64),
        ("seconds", float("inf")),
        ("seconds", 0.0),
        ("extra", True),
        ("levels", []),
    ],
)
def test_wrong_support_or_cost(tmp_path, key, value):
    _write(tmp_path, {**_record(), key: value})
    with pytest.raises(ValueError):
        _verify(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("stride", 16),
        ("positive", 0),
        ("locations", 0),
        ("quality_sum", 81.0),
        ("quality_sum", float("nan")),
        ("before_sha256", "short"),
        ("after_l2", 0.5),
        ("delta_l2", 5.0),
        ("before_bias", 0.0),
        ("bias_shift", 0.5),
        ("support_logit_gap", 1.0),
        ("covered_boxes", 70),
        ("before_l2", True),
        ("contrast_l2", 0.0),
        ("parameters", 128),
        ("extra", True),
    ],
)
def test_wrong_level(tmp_path, key, value):
    data = _record()
    data["levels"][0][key] = value
    _write(tmp_path, data)
    with pytest.raises(ValueError):
        _verify(tmp_path)


@pytest.mark.parametrize("duplicate", [False, True])
def test_impossible_union_or_duplicate_projection(tmp_path, duplicate):
    data = _record()
    first, second, last = data["levels"]
    if duplicate:
        last["after_sha256"] = second["before_sha256"]
    else:
        first["covered_boxes"] = 8
    _write(tmp_path, data)
    with pytest.raises(ValueError):
        _verify(tmp_path)

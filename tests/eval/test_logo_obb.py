"""四角点、验证阈值及测试隔离。仅用手算几何和临时工作区，不依赖显卡或真实权重。"""

import importlib.machinery
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_jsonl, write_json
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.model import Box, Obj, Sample, Split
from pitchside_ads.data.core.version import write_version
from pitchside_ads.eval.logo_obb import (
    _best_f1,
    _games,
    _match,
    _quad,
    _summarize,
    evaluate_logo_obb,
    quad_iou,
)
from pitchside_ads.models.card import ModelCard, read_card, write_card

pytest.importorskip("cv2")

# 两个矩形同为 (0, 0, 5, 5) 的外接框，但长边垂直，各面积 8，交集面积 2。
A = (0, 1, 1, 0, 5, 4, 4, 5)
B = (0, 4, 4, 0, 5, 1, 1, 5)
LOGO = Obj("logo", Box(0, 0, 5, 5), polygons=(A,))


def test_near_coincident_quad_is_a_complete_detection():
    # 仅把 10×4 的矩形绕中心旋转约 0.00001 度。OpenCV 5.1 的旧求交曾将交集算成零。
    truth = (5, 12, 5, 8, 15, 8, 15, 12)
    pred = (5, 11.999999, 5, 7.999999, 15, 8.000001, 15, 12.000001)
    a, b = _quad(pred), _quad(truth)
    assert quad_iou(a, b) == pytest.approx(1.0, abs=1e-6)
    assert quad_iou(b, a) == pytest.approx(quad_iou(a, b), abs=1e-12)
    gt = Obj("logo", Box(5, 8, 15, 12), polygons=(truth,))
    m, row = _match(Sample("near.png", 20, 20, "labeled", (gt,)), [("logo", 0.9, pred)])
    out = _summarize([m], [row], _best_f1([m]))
    assert out["AP50"] == out["AP50-95"] == out["F1"] == 1


def test_quad_containment_reversed_winding_and_zero_area_contacts():
    outer = _quad((0, 0, 8, 0, 8, 8, 0, 8))
    inner = _quad((2, 2, 2, 6, 6, 6, 6, 2))
    assert quad_iou(inner, outer) == quad_iou(outer, inner) == 0.25
    assert quad_iou(inner, outer, crowd=True) == 1
    assert quad_iou(outer, inner, crowd=True) == 0.25
    for x, y in ((8, 0), (8, 8), (9, 9)):
        other = _quad((x, y, x + 1, y, x + 1, y + 1, x, y + 1))
        assert quad_iou(outer, other) == quad_iou(other, outer) == 0


def test_multi_logo_duplicate_and_confidence_tie():
    # 两个真值，两个同分预测命中第一个。最后一个预测以 IoU=0.5 命中第二个。
    p = (0, 0, 6, 0, 6, 4, 0, 4)
    q = (10, 0, 16, 0, 16, 4, 10, 4)
    r = (12, 0, 18, 0, 18, 4, 12, 4)
    gts = (
        Obj("logo", Box(0, 0, 6, 4), polygons=(p,)),
        Obj("logo", Box(10, 0, 16, 4), polygons=(q,)),
    )
    m, row = _match(
        Sample("multi.png", 20, 10, "labeled", gts),
        [("logo", 0.9, p), ("logo", 0.9, p), ("logo", 0.6, r)],
    )
    assert m.tp[0] == [True, False, True]
    assert m.tp[1] == [True, False, False]
    out = _summarize([m], [row], _best_f1([m]))
    assert (out["threshold"], out["tp"], out["fp"], out["fn"]) == (0.6, 2, 1, 0)
    assert out["F1"] == pytest.approx(0.8)
    ap50 = (51 + 50 * 2 / 3) / 101
    assert out["AP50"] == pytest.approx(ap50)
    assert out["AP50-95"] == pytest.approx((ap50 + 9 * 51 / 101) / 10)


def test_crossing_rectangles_and_perspective():
    assert quad_iou(_quad(A), _quad(B)) == pytest.approx(1 / 7)
    assert quad_iou(_quad(A), _quad(A)) == pytest.approx(1.0)
    trap = _quad((0, 0, 4, 0, 3, 2, 1, 2))
    whole = _quad((0, 0, 0, 2, 4, 2, 4, 0))
    assert quad_iou(trap, whole) == pytest.approx(6 / 8)
    m, row = _match(Sample("a.png", 6, 6, "labeled", (LOGO,)), [("logo", 0.9, B)])
    out = _summarize([m], [row], 0.5)
    assert out["AP50"] == 0 and (out["fp"], out["fn"]) == (1, 1)
    with pytest.raises(ConfigError, match="没有正确定位"):
        _best_f1([m])


@pytest.mark.parametrize("points", [(0, 0, 2, 2), (0,) * 8, (0, 0, 2, 2, 0, 2, 2, 0)])
def test_bad_quadrilaterals(points):
    with pytest.raises(ConfigError):
        _quad(points)


def test_same_score_group_duplicates_and_empty_predictions():
    sample = Sample("a.png", 6, 6, "labeled", (LOGO,))
    match, row = _match(sample, [("logo", 0.8, A), ("logo", 0.8, A)])
    chosen = _best_f1([match])
    assert chosen == 0.8 and _summarize([match], [row], chosen)["F1"] == 2 / 3
    missed, _ = _match(sample, [])
    with pytest.raises(ConfigError):
        _best_f1([missed])


def test_match_split_and_filename_guard():
    parts = {
        "train/1/1_00_01.png": "train",
        "val/2/2_00_01.png": "val",
        "test/3/3_00_01.png": "test",
    }
    assert _games(Split("preset", {}, parts))["val"] == ["2"]
    for bad in (
        "test/2/2_02_01.png",
        "test/002/002_02_01.png",
        "test/3/4_03_01.png",
        "train/3/3_02_01.png",
    ):
        with pytest.raises(ConfigError):
            _games(Split("preset", {}, {**parts, bad: "test"}))


@pytest.fixture
def pilot(workspace, monkeypatch, request):
    name = "football-logo-ee"
    parts, samples = {}, []
    for game, part in enumerate(("train", "val", "test"), 1):
        for crop in (1, 2):
            number = str(game).zfill(getattr(request, "param", 1))
            sid = f"{part}/{number}/{number}_000001_{crop:02d}.png"
            parts[sid] = part
            samples.append(
                Sample(sid, 6, 6, "labeled", (LOGO,))
                if crop == 1
                else Sample(sid, 6, 6, "no_objects")
            )

    def export(out):
        for sid, part in parts.items():
            path = out / part / "images" / sid
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (6, 6)).save(path)

    settings = {
        "classes": ["logo"],
        "task": "obb",
        "source": {"format": "yolo"},
        "split": {"method": "preset"},
    }
    version, _ = write_version(
        name,
        fingerprint_of("obb-fixture"),
        samples=samples,
        split=Split("preset", {}, parts),
        info={"settings": settings, "export": {"data_yaml": "export/data.yaml"}},
        build_export=export,
    )
    with start_run("train", dataset=name) as run:
        weights = run.path("best.pt")
        weights.write_bytes(b"synthetic")
        card = ModelCard(
            ref=run.ref,
            display_name="fixture",
            arch="fixture",
            task="obb",
            classes=["logo"],
            imgsz=320,
            dataset=f"{name}@{version.version}",
            dataset_fp=version.info["fingerprints"]["dataset"],
            metrics={},
            weights={"best": "best.pt", "md5": hash_file(weights, "md5")},
            predictor="ultralytics",
            aliases=["pilot"],
            thresholds={"logo": 0.33},
        )
        run.add_input("dataset", card.dataset)
        run.add_input("dataset_fp", card.dataset_fp)
        write_card(run.dir, card)

    calls = []

    class YOLO:
        task = "obb"

        def __init__(self, path):
            assert Path(path) == weights
            self.names = {0: "logo"}

        def predict(self, path, **kwargs):
            name = Path(path).name
            calls.append((name, kwargs))
            detections = {
                "2_000001_01.png": [(0.8, A), (0.2, B)],
                "2_000001_02.png": [(0.3, B)],
                "3_000001_01.png": [(0.7, A), (0.9, B)],
                "3_000001_02.png": [],
            }[name.lstrip("0")]
            boxes = SimpleNamespace(
                cls=np.zeros(len(detections)),
                conf=SimpleNamespace(tolist=lambda: [s for s, _ in detections], device="cpu"),
                xyxyxyxy=np.array([q for _, q in detections]).reshape(-1, 4, 2),
            )
            return [SimpleNamespace(obb=boxes)]

    package = ModuleType("ultralytics")
    package.__spec__ = importlib.machinery.ModuleSpec("ultralytics", None)
    package.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", package)
    return SimpleNamespace(card=card, root=run.dir, calls=calls, backend=YOLO)


def test_frozen_test_and_ap_uses_full_ranking(pilot):
    val = evaluate_logo_obb("pilot", part="val", device="cpu")
    assert len(pilot.calls) == 2 and val["threshold"] == 0.8
    assert val["AP50"] == val["AP50-95"] == val["F1"] == 1
    test = evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    assert len(pilot.calls) == 4 and all(p == pilot.calls[0][1] for _, p in pilot.calls)
    assert test["thresholds_from"] == val["ref"] and test["threshold"] == 0.8
    assert test["by_game"]["3"]["fn"] == 1 and test["by_game"]["3"]["images"] == 2
    assert val["by_game"]["2"]["tp"] == 1
    assert test["AP50"] == test["AP50-95"] == 0.5
    assert (test["tp"], test["fp"], test["fn"], test["F1"]) == (0, 1, 1, 0)
    rows = read_jsonl(runs_dir() / test["ref"] / "predictions.jsonl")
    assert rows[0]["detections"][0]["quad"] == list(B) and rows[0]["fn"] == 1
    assert rows[1]["detections"] == []
    assert read_card(pilot.root) == pilot.card
    with pytest.raises(ConfigError, match="OBB 验证运行"):
        evaluate_logo_obb("pilot", part="test", calibration=test["ref"])
    write_json(runs_dir() / val["ref"] / "metrics.json", {**val, "threshold": 0.6})
    with pytest.raises(ConfigError, match="结果完整"):
        evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    assert len(pilot.calls) == 4


def test_reject_tampered_validation_predictions(pilot):
    val = evaluate_logo_obb("pilot", part="val", device="cpu")
    (runs_dir() / val["ref"] / "predictions.jsonl").write_text("", encoding="utf8")
    with pytest.raises(ConfigError, match="验证运行"):
        evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    assert len(pilot.calls) == 2


def test_wrong_task_or_simulated_model_refused(pilot):
    pilot.backend.task = "detect"
    with pytest.raises(PitchsideError, match="obb"):
        evaluate_logo_obb("pilot")
    pilot.card.simulated = True
    write_card(pilot.root, pilot.card)
    with pytest.raises(ConfigError, match="真实"):
        evaluate_logo_obb("pilot")
    assert not pilot.calls


@pytest.mark.parametrize("part,calibration", [("train", None), ("test", None), ("val", "demo")])
def test_only_validation_can_calibrate(part, calibration):
    with pytest.raises(ConfigError, match="校准"):
        evaluate_logo_obb("unused", part=part, calibration=calibration)


def test_bad_device_does_not_request_test_samples(pilot, monkeypatch):
    from pitchside_ads.eval import logo_obb

    val = evaluate_logo_obb("pilot", device="cpu")
    gate = logo_obb.check_gate
    requested = []

    def record(model, *, part):
        requested.append(part)
        return gate(model, part=part)

    monkeypatch.setattr(logo_obb, "check_gate", record)
    with pytest.raises(ConfigError, match="测试设备"):
        evaluate_logo_obb("pilot", part="test", calibration=val["ref"], device="0")
    assert requested == ["val"] and len(pilot.calls) == 2


def test_reject_changed_weights_during_obb_validation(pilot, monkeypatch):
    predict = pilot.backend.predict

    def replace(self, path, **kwargs):
        result = predict(self, path, **kwargs)
        (pilot.root / "best.pt").write_bytes(b"replaced")
        return result

    monkeypatch.setattr(pilot.backend, "predict", replace)
    with pytest.raises(ConfigError, match="模型权重已变化"):
        evaluate_logo_obb("pilot", device="cpu")


@pytest.mark.parametrize("pilot", [3], indirect=True)
def test_game_totals_include_zero_padded_ids(pilot):
    val = evaluate_logo_obb("pilot", device="cpu")
    assert {name: g["images"] for name, g in val["by_game"].items()} == {"2": 2}
    assert val["by_game"]["2"]["tp"] == val["tp"] == 1
    assert sum(g["instances"] for g in val["by_game"].values()) == val["instances"]

"""复用 4×2 和 6×6 的隔离合成夹具，逐像素、逐角点复现验证输出。"""

from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_jsonl
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.football import inference
from pitchside_ads.models.card import write_card

HERE = Path(__file__).resolve().parents[1] / "eval"
boards = run_path(str(HERE / "test_board_masks.py"))["boards"]
if find_spec("cv2") is not None:
    pilot = run_path(str(HERE / "test_logo_obb.py"))["pilot"]


@pytest.mark.parametrize("mode", ["instance", "pixel", "mirror"])
def test_replay_masks_including_confidence_ties_and_empty_frame(boards, monkeypatch, mode):
    if mode in ("pixel", "mirror"):
        boards.card.predictor = "board-union"
        write_card(boards.root, boards.card)

        def predict(path):
            p = np.zeros((2, 4), np.float32)
            if path.name == "000.png":
                p[0] = [0.7, 0.9, 0.2, 0]
            return p

        def load(*args, **kw):
            assert kw.get("hflip") is (True if mode == "mirror" else None)
            return SimpleNamespace(mask_device="cpu", predict_probabilities=predict)

        monkeypatch.setattr(board_masks, "load_predictor", load)
        monkeypatch.setattr(inference, "load_predictor", load)
    report = board_masks.evaluate_board_masks(
        boards.card.ref, thresholds=[0.2, 0.7, 0.8, 0.95], device="cpu", hflip=mode == "mirror"
    )
    target, frozen = inference.validation_source(boards.card.ref, report["ref"])
    assert target.part == "val"
    runner = inference.CalibratedPredictor(target.model, frozen)
    assert runner.threshold == (0.8 if mode == "instance" else 0.7)
    if mode == "mirror":
        for invalid in (1, 0, "true", False, None):
            with pytest.raises(ConfigError, match="镜像"):
                inference.CalibratedPredictor(
                    target.model, {**frozen, "params": {**frozen["params"], "hflip": invalid}}
                )
    for sample in target.samples:
        expected = runs_dir() / report["ref"] / "masks" / sample.id
        result = runner.predict(target.images / sample.id, (sample.width, sample.height))
        assert result.dtype == np.bool_ and runner.device == "cpu"
        with Image.open(expected) as image:
            np.testing.assert_array_equal(result, np.asarray(image) > 0)


@pytest.mark.skipif(find_spec("cv2") is None, reason="OBB 需要 OpenCV")
def test_replay_quads_including_threshold_tie(pilot):
    report = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    target, frozen = inference.validation_source(pilot.card.ref, report["ref"])
    runner = inference.CalibratedPredictor(target.model, frozen)
    assert runner.threshold == 0.8
    rows = read_jsonl(runs_dir() / report["ref"] / "predictions.jsonl")
    for sample, row in zip(target.samples, rows, strict=True):
        out = runner.predict(target.images / sample.id, (sample.width, sample.height))
        assert runner.device == "cpu"
        assert out == [
            {"quad": d["quad"], "score": d["score"]} for d in row["detections"] if d["score"] >= 0.8
        ]


@pytest.mark.parametrize(
    "key,value",
    [
        ("weights_sha256", "wrong"),
        ("part", "test"),
        ("model", "other"),
        ("simulated", True),
        ("operator", ">"),
        ("threshold", float("inf")),
        ("threshold", True),
        ("dataset_fp", "other"),
        ("retina_masks", False),
        ("params", {}),
        ("thresholds_from", "other"),
    ],
)
def test_reject_mismatched_calibration_before_weight_loading(boards, monkeypatch, key, value):
    val = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.4])
    target, frozen = inference.validation_source(boards.card.ref, val["ref"])
    monkeypatch.setattr(
        inference, "load_predictor", lambda *args, **kwargs: pytest.fail("不应加载模型")
    )
    with pytest.raises(ConfigError):
        inference.CalibratedPredictor(target.model, {**frozen, key: value})


@pytest.mark.parametrize("task", ["obb", "segment"])
def test_inline_rgb_does_not_use_a_filename_or_a_temporary_file(task, monkeypatch):
    from pitchside_ads.models.predictors.yolo import UltralyticsPredictor

    image = Image.new("RGB", (9, 7), (10, 71, 91))
    backend = UltralyticsPredictor.__new__(UltralyticsPredictor)
    backend.args = {}
    backend.classes = ["logo" if task == "obb" else "board"]
    seen = []

    class Vector(list):
        def tolist(self):
            return self

        def reshape(self, *args):
            return self

        device = "cpu"

    class Boxes:
        cls = Vector([0])
        conf = Vector([0.9])
        xyxyxyxy = Vector([[1, 1, 6, 1, 6, 4, 1, 4]])

        def __len__(self):
            return 1

    class Masks:
        shape = (1, 7, 9)

        def cpu(self):
            return self

        def numpy(self):
            return SimpleNamespace(data=np.ones(self.shape, dtype=bool))

    def predict(source, **kwargs):
        seen.append(source)
        return [SimpleNamespace(obb=Boxes(), boxes=Boxes(), masks=Masks(), orig_shape=(7, 9))]

    monkeypatch.setattr(backend, "_load", lambda: SimpleNamespace(task=task, predict=predict))
    runner = inference.CalibratedPredictor.__new__(inference.CalibratedPredictor)
    runner.task, runner.dense, runner.threshold = task, False, 0.9
    runner._predict = backend.predict_quads if task == "obb" else backend.predict_masks
    for bad, dims in [(image, (7, 9)), (image.convert("L"), (9, 7)), ("no", (9, 7))]:
        with pytest.raises(ConfigError, match="RGB"):
            runner.predict(bad, dims)
    out = runner.predict(image, image.size)
    assert len(seen) == 1 and seen[0] is image
    if task == "segment":
        assert out.shape == (7, 9) and out.all()
    else:
        assert out == [{"quad": [1, 1, 6, 1, 6, 4, 1, 4], "score": 0.9}]

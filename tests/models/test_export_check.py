"""导出后核对：原模型和导出的模型预测同一批图，比较结果，写进导出记录。"""

import pytest

from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.card import write_card
from pitchside_ads.models.catalog import add_export, find_model
from pitchside_ads.models.exporter import EXPORTERS, check_export, compare_predictions
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS


def test_compare_predictions_by_hand():
    """两张图：第一张两个框都配上（一个偏了 1 像素、置信度差 0.05）；第二张导出后多出一个框。"""
    reference = [
        [Detection("helmet", 0.9, 0, 0, 20, 20), Detection("head", 0.8, 40, 40, 60, 60)],
        [Detection("helmet", 0.7, 0, 0, 20, 20)],
    ]
    candidate = [
        [Detection("helmet", 0.85, 1, 0, 21, 20), Detection("head", 0.8, 40, 40, 60, 60)],
        [Detection("helmet", 0.7, 0, 0, 20, 20), Detection("head", 0.3, 70, 70, 90, 90)],
    ]
    result = compare_predictions(reference, candidate)
    assert (result["reference_boxes"], result["candidate_boxes"], result["matched"]) == (3, 4, 3)
    assert (
        result["matched_ratio"] == 0.75
        and result["max_shift_px"] == 1.0
        and result["max_score_diff"] == 0.05
    )


@pytest.fixture
def shifted_backend(monkeypatch):
    """临时登记“原模型”的预测器 echo，以及导出格式 shifted 和同名的预测器：结果和 echo 一样，只是每个框右移 2 像素。"""
    monkeypatch.setattr(PREDICTORS, "_entries", dict(PREDICTORS._entries))
    monkeypatch.setattr(EXPORTERS, "_entries", dict(EXPORTERS._entries))

    seen = {}

    def boxes(shift):
        return [[Detection("helmet", 0.9, 10 + shift, 10, 30 + shift, 30)] for _ in range(3)]

    @PREDICTORS.register("echo", description="原模型")
    class Echo:
        def __init__(self, model, *, conf: float = 0.25, rect: bool = True):
            seen["rect"] = rect

        def predict(self, images):
            return boxes(0)[: len(images)]

    @PREDICTORS.register("shifted", description="导出的模型")
    class Shifted:
        def __init__(self, model, *, conf: float = 0.25, file: str = ""):
            pass

        def predict(self, images):
            return boxes(2)[: len(images)]

    @EXPORTERS.register("shifted", description="演示用", accepts=("echo",), predictor="shifted")
    class Exporter:
        def __init__(self, model):
            pass

    return seen


def test_check_export_is_written_into_the_record(make_model, shifted_backend, tmp_path):
    """核对结果写进导出记录：全部配上，框最大偏移 2 像素；原模型用正方形输入，和导出的模型看到同样的图。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    entry.card.predictor = "echo"
    write_card(entry.dir, entry.card)
    path = entry.dir / "exports" / "m.shifted"
    path.parent.mkdir()
    path.write_bytes(b"x")
    record = {
        "format": "shifted",
        "file": "exports/m.shifted",
        "md5": hash_file(path, "md5"),
        "params": {},
    }
    add_export(entry, record)
    result = check_export(
        find_model(entry.card.ref), record, [tmp_path / f"{i}.jpg" for i in range(3)]
    )
    assert (result["matched"], result["max_shift_px"], result["predictor"]) == (3, 2.0, "shifted")
    assert find_model(entry.card.ref).card.exports[0]["check"] == result
    assert shifted_backend["rect"] is False  # 原模型用了正方形输入

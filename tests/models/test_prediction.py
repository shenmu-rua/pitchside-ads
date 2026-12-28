"""统一的预测结果：类别名、置信度、绝对像素的框；读写往返一致。"""

import pytest

from pitchside_ads.models.prediction import Detection


def test_detection_rounds_and_round_trips():
    """坐标保留到 0.01 像素，置信度保留 6 位；写成字典再读回来完全一致。"""
    det = Detection("helmet", 0.87654321, 10.004, 20.006, 50, 60.5)
    assert det.box == (10.0, 20.01, 50.0, 60.5) and det.score == 0.876543
    assert det.area == pytest.approx(40.0 * 40.49)
    assert Detection.from_dict(det.to_dict()) == det


@pytest.mark.parametrize(("score", "box"), [(1.2, (0, 0, 1, 1)), (0.5, (10, 0, 5, 1))])
def test_detection_rejects_impossible_values(score, box):
    """置信度超出 0～1、右下角在左上角前面：预测器有缺陷，直接报错。"""
    with pytest.raises(ValueError):
        Detection("helmet", score, *box)

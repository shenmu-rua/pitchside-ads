"""指标：手算得出答案的小例子。IoU、匹配规则、难例与面积范围。"""

import pytest

from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.eval.metrics import (
    GroundTruth,
    average_precision,
    confusion_matrix,
    evaluate,
    iou,
    match_image,
)
from pitchside_ads.models.prediction import Detection


def test_iou_by_hand():
    """两个 10×10 的框错开一半：交集 50，并集 150，IoU = 1/3。群体目标用“交集 ÷ 预测框面积”。"""
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10), crowd=True) == pytest.approx(0.5)


def test_higher_score_gets_the_ground_truth_first():
    """两个预测框都和同一个真实框重合：置信度高的先拿走它，另一个是错（重复框）。"""
    result = match_image(
        [GroundTruth((0, 0, 10, 10))],
        [((1, 0, 11, 10), 0.6), ((0, 0, 10, 10), 0.9)],
        thresholds=[0.5],
    )
    assert result.scores == [0.9, 0.6]
    assert result.tp == [[True, False]] and result.gt_count == 1


def test_threshold_decides_right_or_wrong():
    """IoU 为 1/3 的预测框：阈值 0.3 时算对，0.5 时算错。"""
    result = match_image(
        [GroundTruth((0, 0, 10, 10))], [((5, 0, 15, 10), 0.9)], thresholds=[0.3, 0.5]
    )
    assert result.tp == [[True], [False]]


def test_ignored_ground_truth_neither_rewards_nor_punishes():
    """难例不计入：和它匹配上的预测框不算对也不算错；没被找到也不算漏。"""
    result = match_image(
        [GroundTruth((0, 0, 10, 10), ignore=True)], [((0, 0, 10, 10), 0.9)], thresholds=[0.5]
    )
    assert (result.tp, result.ignored, result.gt_count) == ([[False]], [[True]], 0)


def test_area_range_ignores_boxes_outside_it():
    """只看大目标时：小的真实框不计入；小而没匹配上的预测框也不计入。"""
    small, big = (0, 0, 10, 10), (0, 0, 100, 100)
    result = match_image(
        [GroundTruth(small), GroundTruth(big)],
        [((50, 50, 60, 60), 0.8), (big, 0.9)],
        area_range=(96.0**2, 1e10),
        thresholds=[0.5],
    )
    assert (
        result.gt_count == 1 and result.tp == [[True, False]] and result.ignored == [[False, True]]
    )


# ---------------------------------------------------------------- 平均精度 AP
def test_average_precision_by_hand():
    """两个真实框，三个预测框按置信度依次是 对、错、对：
    召回率 0.5 时精确率 1，召回率 1 时精确率 2/3；101 点插值：(51×1 + 50×2/3) / 101 ≈ 0.834983。"""
    gts = [GroundTruth((0, 0, 10, 10)), GroundTruth((20, 0, 30, 10))]
    dets = [((0, 0, 10, 10), 0.9), ((40, 0, 50, 10), 0.8), ((20, 0, 30, 10), 0.7)]
    assert average_precision([match_image(gts, dets)]) == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_average_precision_without_ground_truth_is_none():
    """这一类一个真实框都没有：AP 无定义（None），不参与平均；有真实框却一个都没找到：AP 为 0。"""
    assert average_precision([match_image([], [((0, 0, 10, 10), 0.9)])]) is None
    assert average_precision([match_image([GroundTruth((0, 0, 10, 10))], [])]) == 0.0


def test_evaluate_reports_overall_per_class_and_by_size():
    """完美的预测：各项都是 1；目标按面积归入小、中、大。"""
    samples = [
        Sample(
            "a.jpg",
            200,
            200,
            "labeled",
            (Obj("helmet", Box(0, 0, 20, 20)), Obj("head", Box(50, 50, 150, 150))),
        ),
        Sample("b.jpg", 200, 200, "labeled", (Obj("helmet", Box(10, 10, 60, 60)),)),
    ]
    predictions = {
        s.id: [Detection(o.cls, 0.9, *o.box.to_list()) for o in s.objects] for s in samples
    }
    result = evaluate(samples, predictions, ["helmet", "head"])
    assert (result["mAP50"], result["mAP50-95"], result["instances"]) == (1.0, 1.0, 3)
    assert result["per_class"]["head"] == {"AP50": 1.0, "AP50-95": 1.0, "instances": 1}
    assert {k: v["instances"] for k, v in result["by_size"].items()} == {
        "small": 1,
        "medium": 1,
        "large": 1,
    }


def test_a_missing_class_counts_as_zero():
    """head 一个都没预测出来：head 的 AP 为 0，拉低 mAP；没有预测的图片当作没有预测。"""
    samples = [
        Sample(
            "a.jpg",
            100,
            100,
            "labeled",
            (Obj("helmet", Box(0, 0, 20, 20)), Obj("head", Box(50, 50, 80, 80))),
        )
    ]
    result = evaluate(
        samples, {"a.jpg": [Detection("helmet", 0.9, 0, 0, 20, 20)]}, ["helmet", "head"]
    )
    assert result["per_class"]["head"]["AP50"] == 0.0 and result["mAP50"] == 0.5
    assert evaluate(samples, {}, ["helmet", "head"])["mAP50"] == 0.0


# ---------------------------------------------------------------- 混淆矩阵
def test_confusion_matrix_by_hand():
    """一张图：helmet 被认成 head、head 漏检、多出一个背景误报、一个低置信度的框不计。
    行是预测、列是真实，最后一行、一列是背景。"""
    sample = Sample(
        "a.jpg",
        100,
        100,
        "labeled",
        (Obj("helmet", Box(0, 0, 20, 20)), Obj("head", Box(50, 50, 70, 70))),
    )
    found = [
        Detection("head", 0.9, 1, 1, 21, 21),  # helmet 被认成 head
        Detection("helmet", 0.8, 80, 0, 99, 20),  # 背景误报
        Detection("head", 0.1, 50, 50, 70, 70),  # 置信度太低，不计
    ]
    result = confusion_matrix([sample], {"a.jpg": found}, ["helmet", "head"])
    assert result["labels"] == ["helmet", "head", "background"]
    assert result["matrix"] == [
        [0, 0, 1],  # 预测 helmet：一个背景误报
        [1, 0, 0],  # 预测 head：其实是 helmet
        [0, 1, 0],  # 背景（没预测出来）：漏了一个 head
    ]

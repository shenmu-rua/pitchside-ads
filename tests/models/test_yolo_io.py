"""YOLO 的前处理与后处理：等比缩放并填充；解码、按类别 NMS、坐标还原。答案都能手算。"""

import numpy as np
import pytest
from PIL import Image

from pitchside_ads.models.yolo_io import Letterbox, decode, letterbox, nms


def test_letterbox_keeps_the_aspect_ratio(tmp_path):
    """64×48 的图缩进 32×32：比例 0.5，缩成 32×24，上下各填 4 行灰色；像素已经除以 255。"""
    image = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48), (255, 0, 0)).save(image)
    array, letter = letterbox(image, 32)
    assert array.shape == (1, 3, 32, 32) and array.dtype == np.float32
    assert (letter.gain, letter.left, letter.top, letter.width, letter.height) == (
        0.5,
        0,
        4,
        64,
        48,
    )
    assert array[0, 0, 0, 0] == pytest.approx(114 / 255) and array[0, 0, 16, 16] == pytest.approx(
        1.0, abs=0.02
    )


def test_nms_removes_overlapping_boxes():
    """三个框：前两个几乎重合，留下置信度高的；第三个离得远，留下。"""
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=np.float32)
    assert nms(boxes, np.array([0.6, 0.9, 0.5]), iou=0.5) == [1, 2]


def test_decode_filters_suppresses_per_class_and_restores_coordinates():
    """四个候选框：一个置信度太低；两个重合但类别不同，都留下；同类重合的去掉一个。
    画布上的坐标还原到原图：减去填充，除以缩放比例，裁到图内。"""
    #                 cx   cy   w    h   helmet head
    columns = np.array([
        [10, 10, 4, 4, 0.9, 0.1],   # helmet
        [10, 10, 4, 4, 0.2, 0.8],   # 和上一个重合，但是 head：留下
        [10.5, 10, 4, 4, 0.7, 0.1],  # 和第一个重合的 helmet：去掉
        [25, 25, 4, 4, 0.1, 0.2],   # 置信度太低
    ], dtype=np.float32).T  # fmt: skip
    letter = Letterbox(gain=0.5, left=0, top=4, width=64, height=48)
    found = decode(columns, ["helmet", "head"], letter, conf=0.25, iou=0.5)
    assert [(d.cls, d.score) for d in found] == [("helmet", 0.9), ("head", 0.8)]
    # 画布上是 (8, 8, 12, 12)：x 减 0、y 减 4，再除以 0.5
    assert found[0].box == (16.0, 8.0, 24.0, 16.0)

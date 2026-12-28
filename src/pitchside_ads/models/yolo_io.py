"""YOLO 检测模型的输入与输出（ADR 0028）。

用 Ultralytics 预测时，前处理和后处理都由它完成。换成 ONNX Runtime、TensorRT 这样的后端，拿到的只是一个
计算图：喂进去一个 (1, 3, S, S) 的数组，吐出来一个 (1, 4 + 类别数, N) 的数组。中间这两头的事要平台自己做：

- 前处理：按显示方向转正，等比缩放到 S×S 以内，四周用灰色（114）填满，像素除以 255，排成“通道、高、宽”；
- 后处理：每一列是一个候选框（中心 x、中心 y、宽、高，以及每个类别的置信度），取置信度最高的类别，
  过滤掉低于阈值的，按类别分别做非极大值抑制（NMS），再把坐标从 S×S 的画布还原到原图。

numpy 在函数内部导入：只有用到这些后端的电脑才需要它。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from pitchside_ads.models.prediction import Detection

PAD_VALUE = 114  # 填充用的灰色，和 Ultralytics 训练时一致


@dataclass(frozen=True)
class Letterbox:
    """缩放和填充的参数：还原坐标时要用。

    Attributes:
        gain: 缩放比例。
        left, top: 图像在画布上的左上角。
        width, height: 原图（显示方向）的宽和高。
    """

    gain: float
    left: int
    top: int
    width: int
    height: int


def letterbox(image: Path | Image.Image, size: int) -> tuple[Any, Letterbox]:
    """做好前处理：返回 (1, 3, size, size) 的 float32 数组和缩放参数。

    image 可以是文件（读出来按 EXIF 转正），也可以是内存里已经转正的 RGB 图像（比如视频里的一帧）。
    """
    import numpy as np

    if isinstance(image, Image.Image):
        picture = image.convert("RGB")
    else:
        with Image.open(image) as raw:
            picture = ImageOps.exif_transpose(raw).convert("RGB")
    width, height = picture.size
    gain = min(size / width, size / height)
    new_w, new_h = round(width * gain), round(height * gain)
    left, top = round((size - new_w) / 2 - 0.1), round((size - new_h) / 2 - 0.1)
    canvas = Image.new("RGB", (size, size), (PAD_VALUE,) * 3)
    canvas.paste(picture.resize((new_w, new_h), Image.BILINEAR), (left, top))
    array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(array), Letterbox(gain, left, top, width, height)


def nms(boxes: Any, scores: Any, iou: float) -> list[int]:
    """非极大值抑制：按置信度从高到低，留下一个框，就去掉和它重合（IoU 大于阈值）的其余框。返回留下的下标。"""
    import numpy as np

    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        w = np.clip(
            np.minimum(boxes[best, 2], boxes[rest, 2]) - np.maximum(boxes[best, 0], boxes[rest, 0]),
            0,
            None,
        )
        h = np.clip(
            np.minimum(boxes[best, 3], boxes[rest, 3]) - np.maximum(boxes[best, 1], boxes[rest, 1]),
            0,
            None,
        )
        inter = w * h
        order = rest[inter / (area[best] + area[rest] - inter + 1e-9) <= iou]
    return keep


def decode(
    output: Any,
    classes: list[str],
    letter: Letterbox,
    *,
    conf: float,
    iou: float,
    max_det: int = 300,
) -> list[Detection]:
    """后处理：把一张图的输出 (4 + 类别数, N) 变成统一的预测结果，按置信度从高到低。"""
    import numpy as np

    output = np.asarray(output, dtype=np.float32)
    scores_all = output[4:].T
    cls = scores_all.argmax(axis=1)
    score = scores_all.max(axis=1)
    keep = score >= conf
    cx, cy, w, h = (output[i][keep] for i in range(4))
    cls, score = cls[keep], score[keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    # 按类别分别做 NMS：把不同类别的框挪到互不重叠的位置，一次 NMS 就够了
    offset = boxes + cls[:, None].astype(np.float32) * 7680.0
    chosen = nms(offset, score, iou)[:max_det]
    found = []
    for i in chosen:
        x1, y1, x2, y2 = boxes[i]
        x1, x2 = (np.clip((v - letter.left) / letter.gain, 0, letter.width) for v in (x1, x2))
        y1, y2 = (np.clip((v - letter.top) / letter.gain, 0, letter.height) for v in (y1, y2))
        found.append(
            Detection(
                classes[int(cls[i])], float(score[i]), float(x1), float(y1), float(x2), float(y2)
            )
        )
    return found

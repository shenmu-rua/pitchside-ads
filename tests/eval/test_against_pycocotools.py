"""与官方实现 pycocotools 对照：同一份预测，平台算的指标与它的差值不超过 0.001（SRS FR-EVAL-05）。

手算的小例子只能覆盖几种情况。这里随机造一份“像样”的数据：三个类别，大中小的目标都有，有群体目标；
预测框有偏有准、有漏有错、有重复。两边各算一遍，逐项比较。随机种子固定，每次都是同一份数据。
"""

import contextlib
import io
import random

import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.eval.metrics import evaluate
from pitchside_ads.models.prediction import Detection

CLASSES = ["helmet", "head", "vest"]


def scenario(seed: int):
    """随机造 40 张图的真实框和预测框。"""
    rng = random.Random(seed)
    samples, predictions = [], {}
    for i in range(40):
        objects, found = [], []
        for _ in range(rng.randint(0, 6)):
            w = rng.choice(
                [rng.uniform(8, 30), rng.uniform(35, 90), rng.uniform(100, 180)]
            )  # 小、中、大
            h = w * rng.uniform(0.6, 1.4)
            x, y = rng.uniform(0, 400 - w), rng.uniform(0, 300 - h)
            cls = rng.choice(CLASSES)
            objects.append(Obj(cls, Box(x, y, x + w, y + h), crowd=rng.random() < 0.05))
            if rng.random() < 0.8:  # 找到了，带点偏差，偶尔认错类别
                dx, dy = rng.uniform(-0.3, 0.3) * w, rng.uniform(-0.3, 0.3) * h
                guess = cls if rng.random() < 0.85 else rng.choice(CLASSES)
                found.append(
                    Detection(
                        guess, rng.random(), max(0, x + dx), max(0, y + dy), x + dx + w, y + dy + h
                    )
                )
        for _ in range(rng.randint(0, 3)):  # 误报
            w = rng.uniform(10, 120)
            x, y = rng.uniform(0, 400 - w), rng.uniform(0, 300 - w)
            found.append(Detection(rng.choice(CLASSES), rng.random() * 0.6, x, y, x + w, y + w))
        sample_id = f"{i:03d}.jpg"
        samples.append(
            Sample(sample_id, 400, 300, "labeled" if objects else "no_objects", tuple(objects))
        )
        predictions[sample_id] = found
    return samples, predictions


def coco_eval(samples, predictions):
    """把同一份数据交给 pycocotools，返回它的 COCOeval（已经算完）。"""
    images, annotations, results = [], [], []
    for image_id, sample in enumerate(samples, 1):
        images.append({"id": image_id, "width": sample.width, "height": sample.height})
        for obj in sample.objects:
            b = obj.box
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": CLASSES.index(obj.cls) + 1,
                "bbox": [b.x1, b.y1, b.width, b.height], "area": b.width * b.height, "iscrowd": int(obj.crowd),
            })  # fmt: skip
        for d in predictions[sample.id]:
            results.append({"image_id": image_id, "category_id": CLASSES.index(d.cls) + 1,
                            "bbox": [d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1], "score": d.score})  # fmt: skip
    gt = COCO()
    gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)],
    }
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools 会打印很多东西
        gt.createIndex()
        dt = gt.loadRes(results)
        result = COCOeval(gt, dt, "bbox")
        result.evaluate()
        result.accumulate()
        result.summarize()
    return result


def class_ap(coco: COCOeval, k: int, t: slice) -> float:
    """pycocotools 里第 k 个类别、全部面积、100 个框时，指定 IoU 阈值范围的 AP。"""
    values = coco.eval["precision"][t, :, k, 0, 2]
    values = values[values > -1]
    return float(values.mean())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_metrics_agree_with_pycocotools(seed):
    """mAP50-95、mAP50、小中大三档、每个类别的 AP：与 pycocotools 的差值都不超过 0.001。"""
    samples, predictions = scenario(seed)
    ours = evaluate(samples, predictions, CLASSES)
    coco = coco_eval(samples, predictions)
    stats = coco.stats  # [mAP50-95, mAP50, mAP75, 小, 中, 大, …]
    assert ours["mAP50-95"] == pytest.approx(stats[0], abs=1e-3)
    assert ours["mAP50"] == pytest.approx(stats[1], abs=1e-3)
    for i, size in ((3, "small"), (4, "medium"), (5, "large")):
        assert ours["by_size"][size]["mAP50-95"] == pytest.approx(stats[i], abs=1e-3)
    for k, cls in enumerate(CLASSES):
        assert ours["per_class"][cls]["AP50-95"] == pytest.approx(
            class_ap(coco, k, slice(None)), abs=1e-3
        )
        assert ours["per_class"][cls]["AP50"] == pytest.approx(
            class_ap(coco, k, slice(0, 1)), abs=1e-3
        )

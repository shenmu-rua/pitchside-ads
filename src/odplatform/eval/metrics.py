"""目标检测的指标，按 COCO 的标准定义计算（ADR 0024）。

一个预测框算不算“检测对了”，看它和真实框重合了多少，用交并比 IoU 衡量。COCO 的匹配规则：每张图、每个类别，
预测框按置信度从高到低，依次去找还没被匹配、IoU 最大且不低于阈值的真实框；找到了是“对”（TP），找不到是“错”（FP）。
难例和群体目标（crowd）不计入：和它们匹配上的预测框既不算对也不算错。
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))  # 0.50, 0.55, …, 0.95
AREA_RANGES = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}
MAX_DETS = 100  # COCO：每张图每个类别最多看 100 个预测框

Box = tuple[float, float, float, float]  # (x1, y1, x2, y2)


def area(box: Box) -> float:
    """框的面积。"""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Box, b: Box, *, crowd: bool = False) -> float:
    """交并比：交集面积 ÷ 并集面积。和群体目标比时，COCO 用“交集 ÷ 预测框面积”。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    union = area(a) if crowd else area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class GroundTruth[Shape]:
    """一个真实框。ignore 为 True 表示难例或群体目标：不计入指标。crowd 决定 IoU 的算法。"""

    box: Shape
    ignore: bool = False
    crowd: bool = False


@dataclass(frozen=True)
class ImageMatch:
    """一张图、一个类别、一个面积范围的匹配结果。

    Attributes:
        scores: 参与评估的预测框的置信度（从高到低，最多 MAX_DETS 个）。
        tp: tp[t][d]：第 t 个 IoU 阈值下，第 d 个预测框是否“对”。
        ignored: ignored[t][d]：是否不计入（匹配到难例，或者没匹配上且不在面积范围内）。
        gt_count: 计入的真实框个数。
    """

    scores: list[float]
    tp: list[list[bool]]
    ignored: list[list[bool]]
    gt_count: int


def match_image(
    gts: Sequence[GroundTruth[Box]],
    dets: Sequence[tuple[Box, float]],
    *,
    area_range: tuple[float, float] = AREA_RANGES["all"],
    thresholds: Sequence[float] = IOU_THRESHOLDS,
) -> ImageMatch:
    """按 COCO 的规则匹配一张图里同一个类别的真实框和预测框。

    Args:
        gts: 真实框。
        dets: 预测框：(框, 置信度)。
        area_range: 面积范围；范围外的真实框不计入，范围外且没匹配上的预测框也不计入。
        thresholds: IoU 阈值。
    """
    return match_shapes(gts, dets, area=area, iou=iou, area_range=area_range, thresholds=thresholds)


def match_shapes[Shape](
    gts: Sequence[GroundTruth[Shape]],
    dets: Sequence[tuple[Shape, float]],
    *,
    area: Callable[[Shape], float],
    iou: Callable[..., float],
    area_range: tuple[float, float] = AREA_RANGES["all"],
    thresholds: Sequence[float] = IOU_THRESHOLDS,
) -> ImageMatch:
    """共用 COCO 匹配规则。几何实现提供面积和支持 crowd 口径的交并比。"""
    lo, hi = area_range
    gt_ignore = [g.ignore or area(g.box) < lo or area(g.box) > hi for g in gts]
    order = sorted(range(len(gts)), key=lambda i: gt_ignore[i])  # 计入的真实框排在前面（稳定排序）
    gts = [gts[i] for i in order]
    gt_ignore = [gt_ignore[i] for i in order]
    dets = sorted(dets, key=lambda d: -d[1])[:MAX_DETS]
    ious = [[iou(d[0], g.box, crowd=g.crowd) for g in gts] for d in dets]

    tp, ignored = [], []
    for t in thresholds:
        gt_used = [False] * len(gts)
        row_tp, row_ig = [], []
        for di, (box, _) in enumerate(dets):
            best, m = min(t, 1 - 1e-10), -1
            for gi, g in enumerate(gts):
                if gt_used[gi] and not g.crowd:
                    continue
                if m > -1 and not gt_ignore[m] and gt_ignore[gi]:
                    break  # 已经匹配到计入的真实框，不再换成不计入的
                if ious[di][gi] < best:
                    continue
                best, m = ious[di][gi], gi
            if m == -1:
                row_tp.append(False)
                row_ig.append(area(box) < lo or area(box) > hi)
            else:
                gt_used[m] = True
                row_tp.append(not gt_ignore[m])
                row_ig.append(gt_ignore[m])
        tp.append(row_tp)
        ignored.append(row_ig)
    return ImageMatch([d[1] for d in dets], tp, ignored, sum(not g for g in gt_ignore))


RECALL_POINTS = tuple(i / 100 for i in range(101))  # COCO 在 101 个召回率上取精确率


def average_precision(matches: Sequence[ImageMatch], t: int = 0) -> float | None:
    """一个类别在第 t 个 IoU 阈值下的平均精度 AP（COCO 的 101 点插值）。没有计入的真实框时返回 None。

    把所有图的预测框按置信度从高到低排好，逐个累计对和错，得到一串（召回率，精确率）；把精确率改成
    “右边的最大值”（单调不增），再在召回率 0, 0.01, …, 1 这 101 个点上取值求平均。
    """
    total = sum(m.gt_count for m in matches)
    if total == 0:
        return None
    rows = [
        (s, ok)
        for m in matches
        for s, ok, ig in zip(m.scores, m.tp[t], m.ignored[t], strict=True)
        if not ig
    ]
    rows.sort(key=lambda r: -r[0])  # 稳定排序：置信度相同的保持原来的先后
    recall, precision, tp = [], [], 0
    for n, (_, ok) in enumerate(rows, 1):
        tp += ok
        recall.append(tp / total)
        precision.append(tp / n)
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    values = []
    for r in RECALL_POINTS:  # 召回率是不减的：二分查找第一个不小于 r 的位置
        i = bisect.bisect_left(recall, r)
        values.append(precision[i] if i < len(recall) else 0.0)
    return sum(values) / len(values)


def evaluate(samples, predictions, classes: Sequence[str]) -> dict:
    """计算一份评估的全部 COCO 指标。

    Args:
        samples: 真实标注：data.core 的 Sample 列表（按样本身份排好）。难例、群体目标不计入。
        predictions: 样本身份 → 预测框列表（Detection）。没有的样本当作没有预测。
        classes: 类别表。

    Returns:
        {"images", "instances", "mAP50", "mAP50-95", "per_class": {类别: {AP50, AP50-95, instances}},
         "by_size": {small/medium/large: {mAP50, mAP50-95, instances}}}。没有真实框的项为 None。
    """
    matches: dict[tuple[str, str], list[ImageMatch]] = {
        (c, a): [] for c in classes for a in AREA_RANGES
    }
    for sample in samples:
        found = predictions.get(sample.id, [])
        for cls in classes:
            gts = [
                GroundTruth(tuple(o.box.to_list()), o.difficult or o.crowd, o.crowd)
                for o in sample.objects
                if o.cls == cls
            ]
            dets = [(d.box, d.score) for d in found if d.cls == cls]
            for name, rng in AREA_RANGES.items():
                matches[(cls, name)].append(match_image(gts, dets, area_range=rng))

    def summary(area_name: str, cls_list: Sequence[str]) -> tuple[float | None, float | None]:
        ap50 = [
            a for c in cls_list if (a := average_precision(matches[(c, area_name)], 0)) is not None
        ]
        apall = [
            a
            for c in cls_list
            for t in range(len(IOU_THRESHOLDS))
            if (a := average_precision(matches[(c, area_name)], t)) is not None
        ]
        return _mean(ap50), _mean(apall)

    def instances(area_name: str, cls_list: Sequence[str]) -> int:
        return sum(m.gt_count for c in cls_list for m in matches[(c, area_name)])

    map50, map5095 = summary("all", classes)
    result = {
        "images": len(samples),
        "instances": instances("all", classes),
        "mAP50": map50,
        "mAP50-95": map5095,
        "per_class": {},
        "by_size": {},
    }
    for cls in classes:
        ap50, apall = summary("all", [cls])
        result["per_class"][cls] = {
            "AP50": ap50,
            "AP50-95": apall,
            "instances": instances("all", [cls]),
        }
    for name in ("small", "medium", "large"):
        ap50, apall = summary(name, classes)
        result["by_size"][name] = {
            "mAP50": ap50,
            "mAP50-95": apall,
            "instances": instances(name, classes),
        }
    return result


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


CONFUSION_CONF, CONFUSION_IOU = (
    0.25,
    0.45,
)  # 混淆矩阵只看置信度不低于 0.25 的框，IoU 不低于 0.45 算对上


def confusion_matrix(
    samples,
    predictions,
    classes: Sequence[str],
    *,
    conf: float = CONFUSION_CONF,
    iou_threshold: float = CONFUSION_IOU,
) -> dict:
    """混淆矩阵：行是预测的类别，列是真实的类别，最后一行、一列是“背景”。

    每张图里，把置信度够高的预测框和真实框按 IoU 从大到小一对一配对（不看类别）；配上的计入 [预测, 真实]，
    没配上的真实框计入 [背景, 真实]（漏检），没配上的预测框计入 [预测, 背景]（误报）。难例、群体目标不计入。

    Returns:
        {"labels": 类别表 + ["background"], "matrix": 行列都按 labels 排列的二维列表}。
    """
    labels = [*classes, "background"]
    index = {c: i for i, c in enumerate(labels)}
    bg = len(classes)
    matrix = [[0] * len(labels) for _ in labels]
    for sample in samples:
        gts = [o for o in sample.objects if not (o.difficult or o.crowd)]
        ignored = [tuple(o.box.to_list()) for o in sample.objects if o.difficult or o.crowd]
        dets = [d for d in predictions.get(sample.id, []) if d.score >= conf and d.cls in index]
        dets = [
            d for d in dets if all(iou(d.box, g) < iou_threshold for g in ignored)
        ]  # 和难例重合的预测框不计
        pairs = sorted(
            (
                (iou(d.box, tuple(g.box.to_list())), di, gi)
                for di, d in enumerate(dets)
                for gi, g in enumerate(gts)
            ),
            reverse=True,
        )
        used_d, used_g = set(), set()
        for value, di, gi in pairs:
            if value < iou_threshold:
                break
            if di in used_d or gi in used_g:
                continue
            used_d.add(di)
            used_g.add(gi)
            matrix[index[dets[di].cls]][index[gts[gi].cls]] += 1
        for gi, g in enumerate(gts):
            if gi not in used_g:
                matrix[bg][index[g.cls]] += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                matrix[index[d.cls]][bg] += 1
    return {"labels": labels, "matrix": matrix}

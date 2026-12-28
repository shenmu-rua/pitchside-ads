"""错误分析（ADR 0026）：mAP 只是一个数字，看不出下一步该补数据还是该调参数。

把错误分门别类：

- 漏检：该检出的没检出；
- 重复框：同一个目标已经被检出，又多了一个框；
- 类别错：框对了位置，类别错了（把 head 当成了 helmet）；
- 定位不准：类别对了，框偏了（和真实框有重合，但 IoU 不够）；
- 背景误报：附近根本没有目标（把安全帽形状的东西当成了安全帽）。

再按类别和目标大小统计。看完就知道：小目标漏检多，该补远景数据；head 被当成 helmet 多，该补戴类似帽子的样本。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pitchside_ads.eval.metrics import AREA_RANGES, GroundTruth, area, iou, match_image
from pitchside_ads.models.prediction import Detection

KINDS = ("missed", "duplicate", "class", "localization", "background")
KIND_TEXT = {
    "missed": "漏检",
    "duplicate": "重复框",
    "class": "类别错",
    "localization": "定位不准",
    "background": "背景误报",
}
ANALYSIS_CONF, ANALYSIS_IOU, LOCALIZATION_IOU = 0.25, 0.5, 0.1


@dataclass(frozen=True)
class ErrorItem:
    """一个错误。

    Attributes:
        kind: KINDS 之一。
        sample: 样本身份。
        cls: 漏检时是真实类别，其余是预测的类别。
        box: 漏检时是真实框，其余是预测框。
        size: 目标大小：small、medium、large（按 COCO 的面积划分）。
        score: 预测框的置信度；漏检时为 None。
        truth: 类别错时，真实的类别。
    """

    kind: str
    sample: str
    cls: str
    box: tuple[float, float, float, float]
    size: str
    score: float | None = None
    truth: str | None = None


def size_of(box: tuple[float, float, float, float]) -> str:
    """按面积分成小、中、大。"""
    a = area(box)
    return next(
        name
        for name in ("small", "medium", "large")
        if AREA_RANGES[name][0] <= a <= AREA_RANGES[name][1]
    )


def analyze(
    samples,
    predictions: Mapping[str, Sequence[Detection]],
    *,
    conf: float = ANALYSIS_CONF,
    iou_threshold: float = ANALYSIS_IOU,
) -> list[ErrorItem]:
    """找出每一个错误。只看置信度不低于 conf 的预测框（错误分析看的是“推理时会输出的框”）。"""
    errors: list[ErrorItem] = []
    for sample in samples:
        gts = [
            (o.cls, tuple(o.box.to_list())) for o in sample.objects if not (o.difficult or o.crowd)
        ]
        dets = sorted(
            (d for d in predictions.get(sample.id, []) if d.score >= conf), key=lambda d: -d.score
        )
        matched: set[int] = set()
        for d in dets:
            same = [(iou(d.box, box), i) for i, (cls, box) in enumerate(gts) if cls == d.cls]
            free = [(v, i) for v, i in same if i not in matched and v >= iou_threshold]
            if free:
                matched.add(max(free)[1])  # 找到了：不是错误
                continue
            best_same = max((v for v, _ in same), default=0.0)
            other = [(iou(d.box, box), cls) for cls, box in gts if cls != d.cls]
            best_other = max(other, default=(0.0, None))
            if best_same >= iou_threshold:
                kind, truth = "duplicate", None
            elif best_other[0] >= iou_threshold:
                kind, truth = "class", best_other[1]
            elif max(best_same, best_other[0]) >= LOCALIZATION_IOU:
                kind, truth = "localization", None
            else:
                kind, truth = "background", None
            errors.append(ErrorItem(kind, sample.id, d.cls, d.box, size_of(d.box), d.score, truth))
        for i, (cls, box) in enumerate(gts):
            if i not in matched:
                errors.append(ErrorItem("missed", sample.id, cls, box, size_of(box)))
    return errors


def summarize(errors: Sequence[ErrorItem], classes: Sequence[str]) -> dict:
    """按种类、类别、目标大小统计错误数。"""
    return {
        "total": {k: sum(e.kind == k for e in errors) for k in KINDS},
        "by_class": {
            c: {k: sum(e.kind == k and e.cls == c for e in errors) for k in KINDS} for c in classes
        },
        "by_size": {
            s: {k: sum(e.kind == k and e.size == s for e in errors) for k in KINDS}
            for s in ("small", "medium", "large")
        },
        "confused": dict(Counter(f"{e.truth} → {e.cls}" for e in errors if e.kind == "class")),
    }


def worst_samples(errors: Sequence[ErrorItem], kind: str, limit: int) -> list[str]:
    """某种错误最多的几个样本。"""
    counts = Counter(e.sample for e in errors if e.kind == kind)
    return [s for s, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:limit]]


def choose_thresholds(
    samples,
    predictions: Mapping[str, Sequence[Detection]],
    classes: Sequence[str],
    *,
    min_recall: float = 0.9,
) -> dict[str, dict]:
    """为每个类别选推理阈值：召回率不低于 min_recall 的前提下，精确率最高的那个点（ADR 0026）。

    做法：把这一类的预测框按置信度从高到低排开，在每个预测框的置信度处“切一刀”，算出这一刀的精确率和召回率
    （IoU 不低于 0.5 算对）。达不到目标召回率时，退而选 F1 最高的那一刀，并标明没达到。

    Returns:
        {类别: {"threshold", "precision", "recall", "reached"}}；这一类没有真实框或没有预测框时不列出。
    """
    chosen = {}
    for cls in classes:
        rows, total = [], 0
        for sample in samples:
            gts = [
                GroundTruth(tuple(o.box.to_list()), o.difficult or o.crowd, o.crowd)
                for o in sample.objects
                if o.cls == cls
            ]
            dets = [(d.box, d.score) for d in predictions.get(sample.id, []) if d.cls == cls]
            m = match_image(gts, dets, thresholds=[ANALYSIS_IOU])
            total += m.gt_count
            rows += [
                (s, ok) for s, ok, ig in zip(m.scores, m.tp[0], m.ignored[0], strict=True) if not ig
            ]
        if total == 0 or not rows:
            continue
        rows.sort(key=lambda r: -r[0])
        cuts, tp = [], 0
        for n, (score, ok) in enumerate(rows, 1):
            tp += ok
            cuts.append({"threshold": score, "precision": tp / n, "recall": tp / total})
        good = [c for c in cuts if c["recall"] >= min_recall]
        if good:
            best = max(good, key=lambda c: (c["precision"], c["threshold"]))
        else:
            best = max(cuts, key=lambda c: (_f1(c), c["threshold"]))
        chosen[cls] = {k: round(v, 4) for k, v in best.items()} | {"reached": bool(good)}
    return chosen


def _f1(cut: dict) -> float:
    p, r = cut["precision"], cut["recall"]
    return 2 * p * r / (p + r) if p + r else 0.0

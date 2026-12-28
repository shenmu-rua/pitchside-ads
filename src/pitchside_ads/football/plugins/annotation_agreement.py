"""两位标注者在同一批开发图上的对称、一对一目标一致性。"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.data.core.fingerprints import dataset_fingerprint
from pitchside_ads.data.core.model import Obj, Sample, SourceData
from pitchside_ads.data.core.origin import source_part
from pitchside_ads.eval.metrics import iou
from pitchside_ads.football.registry import STAGES


def _index(data: SourceData) -> dict[str, Sample]:
    result = {s.id: s for s in data.samples}
    if (
        not result
        or len(data.samples) != len(result)
        or any(source_part(k) is not None for k in result)
    ):
        raise ConfigError("需要身份唯一的独立开发图片，不接受自带分区的目录")
    return result


def _digest(data: SourceData, name: str) -> str:
    path = data.files[name] if data.files is not None else data.images / name
    return hash_file(path)


def _maximum(edges: list[list[int]]) -> dict[int, int]:
    """用增广路得到最大匹配。一个候选同时覆盖两个框时不会被贪心配对次序影响。"""
    a_to_b, b_to_a = {}, {}
    for root in range(len(edges)):
        pending = deque([root])
        previous = {}
        while pending:
            a = pending.popleft()
            for b in edges[a]:
                if b in previous:
                    continue
                previous[b] = a
                if b in b_to_a:
                    pending.append(b_to_a[b])
                    continue
                while b is not None:
                    a = previous[b]
                    old = a_to_b.get(a)
                    a_to_b[a] = b
                    b_to_a[b] = a
                    b = old
                pending.clear()
                break
    return a_to_b


def _match(
    left: Sample, right: Sample, limit: float, shape: Callable, overlap: Callable
) -> Counter:
    a = [shape(o) for o in left.objects]
    b = [shape(o) for o in right.objects]
    edges = []
    for i, x in enumerate(left.objects):
        scores = []
        for j, y in enumerate(right.objects):
            if (x.cls, x.difficult, x.crowd) != (y.cls, y.difficult, y.crowd):
                continue
            score = overlap(a[i], b[j])
            if score >= limit:
                scores.append((-score, j))
        edges.append([j for _, j in sorted(scores)])
    return Counter(left.objects[i].cls for i in _maximum(edges))


def _score(a: int, b: int, matched: int) -> dict[str, Any]:
    return {
        "left": a,
        "right": b,
        "matched": matched,
        "unmatched": a + b - 2 * matched,
        "agreement": 2 * matched / (a + b) if a + b else None,
    }


def _box(obj: Obj) -> tuple[float, ...]:
    if obj.polygons or obj.keypoints:
        raise ConfigError("水平框比较不会降级轮廓或关键点，四角请使用 quad-agreement")
    if (
        not all(math.isfinite(v) for v in obj.box.to_list())
        or min(obj.box.width, obj.box.height) <= 0
    ):
        raise ConfigError("存在退化或非有限框")
    return tuple(obj.box.to_list())


@STAGES.register(
    "annotation-agreement", description="核对同批开发图的双人水平框标注，按类别与标记做最大匹配"
)
class Agreement:
    geometry = "horizontal_box"

    def __init__(self, *, min_iou: float = 0.5, max_examples: int = 30) -> None:
        if not 0 < min_iou <= 1 or not 1 <= max_examples <= 1000:
            raise ConfigError("一致性 IoU 须在 (0,1]，分歧样例数须为 1 到 1000")
        self.min_iou = min_iou
        self.max_examples = max_examples

    def _geometry(self) -> tuple[Callable, Callable]:
        return _box, iou

    def __call__(self, left: SourceData, right: SourceData) -> dict[str, Any]:
        """分母是两边的目标数之和。未提交的图剔除并计数，双空只进入图级一致率。"""
        a, b = _index(left), _index(right)
        if a.keys() != b.keys():
            raise ConfigError("两份标注的图片身份集合不同")
        shape, overlap = self._geometry()
        ca, cb, matched = Counter(), Counter(), Counter()
        skipped = []
        disagreements = []
        digests = {}
        same = empty = verified_authors = 0
        for name in sorted(a):
            x, y = a[name], b[name]
            digests[name] = _digest(left, name)
            if digests[name] != _digest(right, name) or (x.width, x.height) != (y.width, y.height):
                raise ConfigError(f"{name} 的图片字节或尺寸不一致")
            if "unlabeled" in (x.status, y.status):
                skipped.append(name)
                continue
            if any(s.status == "labeled" and not s.objects for s in (x, y)):
                raise ConfigError(f"{name} 已标注但缺少目标，请确认负样本状态")
            authors = [
                getattr(data, "decisions", {}).get(name, {}).get("completed_by")
                for data in (left, right)
            ]
            if all(actor is not None for actor in authors):
                if authors[0] == authors[1]:
                    raise ConfigError(f"{name} 两份提交来自相同人员编号，不能用于双人一致性")
                verified_authors += 1
            paired = _match(x, y, self.min_iou, shape, overlap)
            ca.update(o.cls for o in x.objects)
            cb.update(o.cls for o in y.objects)
            matched.update(paired)
            missed = len(x.objects) + len(y.objects) - 2 * paired.total()
            if missed:
                disagreements.append((missed, name))
            else:
                same += 1
                empty += not x.objects
        compared = len(a) - len(skipped)
        if not compared:
            raise ConfigError("没有双方都已提交的标注")
        classes = {k: _score(ca[k], cb[k], matched[k]) for k in sorted(ca.keys() | cb.keys())}
        bad = [k for k, v in classes.items() if v["unmatched"]]
        worst = min(
            bad, key=lambda k: (classes[k]["agreement"], -classes[k]["unmatched"], k), default=None
        )
        return {
            "schema": 1,
            "geometry": self.geometry,
            "min_iou": self.min_iou,
            "sources": {
                "images": fingerprint_of(digests),
                "left": dataset_fingerprint(left.samples),
                "right": dataset_fingerprint(right.samples),
            },
            "compared": compared,
            "distinct_author_ids": verified_authors,
            "skipped": skipped,
            "same_empty": empty,
            "image_agreement": same / compared,
            "objects": _score(ca.total(), cb.total(), matched.total()),
            "per_class": classes,
            "worst_class": worst,
            "examples": [
                {"sample": name, "unmatched": n}
                for n, name in sorted(disagreements, key=lambda x: (-x[0], x[1]))[
                    : self.max_examples
                ]
            ],
        }


@STAGES.register(
    "quad-agreement",
    description="用平台凸四角 IoU 对照双人足球标志标注",
    requires=("cv2", "numpy"),
    extra="infer",
)
class QuadAgreement(Agreement):
    geometry = "convex_quad"

    def _geometry(self) -> tuple[Callable, Callable]:
        from pitchside_ads.eval.logo_obb import _quad, quad_iou

        if STAGES.missing("quad-agreement"):
            raise ConfigError("四角标注一致性需要 infer 依赖组")

        def quad(obj: Obj):
            if len(obj.polygons) != 1 or obj.keypoints:
                raise ConfigError("每个目标必须恰好有一个四角轮廓")
            return _quad(obj.polygons[0])

        return quad, quad_iou

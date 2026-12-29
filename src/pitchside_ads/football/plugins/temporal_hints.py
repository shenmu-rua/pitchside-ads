"""Bidirectional review hints within a bounded shot-local window."""

from collections import deque
from dataclasses import dataclass

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES


@dataclass
class _Entry:
    ms: int
    key: str
    match: dict
    brand: str
    vector: object
    color: object
    rank: tuple = ()


@STAGES.register(
    "temporal-hints",
    description="同一镜头内双向核对被拒识的品牌提示",
    requires=("numpy",),
    extra="infer",
)
class TemporalHints:
    def __init__(
        self,
        *,
        window_ms: int,
        capacity: int,
        min_score: float,
        anchor_margin: float,
        stable_score: float,
        stable_margin: float,
        stable_anchor: float,
        near_duplicate: float,
        similarity: float,
        color_distance: float,
        ref_floor: float,
        query_floor: float,
        color_cosine: float,
    ):
        if (
            type(window_ms) is not int
            or not 0 < window_ms <= 60000
            or type(capacity) is not int
            or not 0 < capacity <= 4096
            or not all(
                type(v) in (int, float) and 0 <= v <= 1
                for v in (
                    min_score,
                    anchor_margin,
                    stable_score,
                    stable_margin,
                    stable_anchor,
                    near_duplicate,
                    similarity,
                    color_distance,
                    ref_floor,
                    query_floor,
                    color_cosine,
                )
            )
        ):
            raise ConfigError("跨帧提示参数超出范围")
        self.window = window_ms
        self.history = deque(maxlen=capacity)
        self.segment = None
        self.last = -1
        self.minimum = min_score
        self.margin = anchor_margin
        self.stable_score = stable_score
        self.stable_margin = stable_margin
        self.stable_anchor = stable_anchor
        self.near_duplicate = near_duplicate
        self.similarity = similarity
        self.distance = color_distance
        self.ref_floor = ref_floor
        self.query_floor = query_floor
        self.cosine = color_cosine

    def _support(self, target, anchor):
        import numpy as np

        sim = min(float(np.dot(target.vector, anchor.vector)), 1.0)
        # Weak anchors cannot rehabilitate low scores or ambiguous lookalikes.
        if anchor.match["margin"] < self.margin:
            if target.match["withheld"] == "low_score":
                return
            if not (
                target.match["margin"] >= self.stable_margin
                or sim >= self.near_duplicate
                or (
                    target.match["score"] >= self.stable_score
                    and anchor.match["margin"] >= self.stable_anchor
                )
            ):
                return
        dist = float(np.linalg.norm(target.color - anchor.color))
        rank = (-sim, abs(target.ms - anchor.ms), anchor.key)
        if (
            sim >= self.similarity
            and dist <= self.distance
            and (not target.rank or rank < target.rank)
        ):
            target.rank = rank
            target.match["temporal"] = dict(
                brand_id=anchor.brand, source_id=anchor.key, similarity=sim, color_distance=dist
            )

    def __call__(self, frame, features):
        """Only direct hints can support another frame. Never modify billing fields."""
        import numpy as np

        segment = (frame["cut_id"], frame["width"], frame["height"])
        ms = frame["start_ms"]
        if segment != self.segment or frame["gap_before_ms"] or ms <= self.last:
            self.history.clear()
        self.segment, self.last = segment, ms
        while self.history and ms - self.history[0].ms > self.window:
            self.history.popleft()
        logos = (lgo for lgo in frame["logos"] if lgo.get("match"))
        for logo, (brand, vector, color, ref) in zip(logos, features, strict=True):
            match = logo["match"]
            direct = match.get("best_id")
            if not brand or (
                not direct
                and (
                    match.get("withheld") not in ("low_score", "low_margin")
                    or match["score"] < self.minimum
                    or (match["margin"] or 0) <= 0
                )
            ):
                continue
            color = np.asarray(color)
            a, b = np.linalg.norm(color), np.linalg.norm(ref)
            if b >= self.ref_floor and (
                a <= self.query_floor or np.dot(color, ref) < self.cosine * a * b
            ):
                continue
            entry = _Entry(ms, logo["id"], match, brand, vector, color)
            for old in self.history:
                if (
                    old.ms == ms
                    or old.brand != brand
                    or bool(old.match.get("best_id")) == bool(direct)
                ):
                    continue
                if direct:
                    self._support(old, entry)
                else:
                    self._support(entry, old)
            self.history.append(entry)

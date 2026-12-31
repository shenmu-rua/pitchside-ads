"""按原帧掩膜切片，保留每个校准标志框的来源、复核原因与去重关系。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, floor, isfinite
from typing import TYPE_CHECKING

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES

if TYPE_CHECKING:
    import numpy as np

    from pitchside_ads.football.inference import CalibratedPredictor

type Rect = tuple[int, int, int, int]


def _center_in(quad: tuple[float, ...], core: Rect) -> bool:
    """扩边只提供上下文。候选中心仍由原半开窗口负责。"""
    x, y = sum(quad[::2]) / 4, sum(quad[1::2]) / 4
    return core[0] <= x < core[2] and core[1] <= y < core[3]


def _detail_views(core: Rect, image_size: tuple[int, int]) -> list[Rect]:
    """纵横两种栏面都沿长轴取三个半宽视图，短轴扩出四分之一作上下文。"""
    x, y, right, bottom = core
    w, h = right - x, bottom - y
    long, short = max(w, h), min(w, h)
    length, pad = (long + 1) // 2, short // 4
    a, b, limit = (y, bottom, image_size[1]) if w >= h else (x, right, image_size[0])
    a, b = max(0, a - pad), min(limit, b + pad)
    views = []
    for shift in (0, (long - length) // 2, long - length):
        start = (x if w >= h else y) + shift
        if w >= h:
            views.append((start, a, start + length, b))
        else:
            views.append((a, start, b, start + length))
    return views


def _wide_detail_views(
    board: Rect, mask: np.ndarray, tile_size: int, overlap: float, budget: int
) -> tuple[list[Rect], int]:
    """在整条跨片长栏上均匀分配剩余窗口，依局部掩膜收紧短边。"""
    import numpy as np

    x, y, right, bottom = board
    horizontal = right - x >= bottom - y
    along, end, cross, limit = (x, right, y, bottom) if horizontal else (y, bottom, x, right)
    pixels = mask if horizontal else mask.T
    length = (tile_size + 1) // 2
    span = end - along - length
    step = max(1, floor(length * (1 - overlap)))
    planned = 1 + (span + step - 1) // step
    count = min(planned, budget)
    views = []
    for k in range(count):
        start = along + (k * span // (count - 1) if count > 1 else span // 2)
        stop = start + length
        rows = np.flatnonzero(pixels[cross:limit, start:stop].any(axis=1))
        if not rows.size:
            continue
        a, b = cross + int(rows[0]), cross + int(rows[-1]) + 1
        pad = (b - a) // 4
        a, b = max(0, a - pad), min(pixels.shape[0], b + pad)
        views.append((start, a, stop, b) if horizontal else (a, start, b, stop))
    return views, planned - count


@dataclass(frozen=True, slots=True)
class LogoCandidate:
    """quad 是原帧像素系的八个数。patch 只在可送去识别时存在，不参与导出。"""

    tile_index: int
    quad: tuple[float, ...]
    score: float
    coverage: float
    reasons: tuple[str, ...]
    duplicate_of: int | None = None
    patch: Image.Image | None = field(default=None, repr=False, compare=False)
    review_reason: str | None = None
    template_hint: str | None = None
    template_score: float | None = None
    template_anchor: int | None = None


@dataclass(frozen=True, slots=True)
class LogoFrame:
    tiles: tuple[Rect, ...]
    candidates: tuple[LogoCandidate, ...]
    ignored_components: int
    skipped_tiles: int


def _coverage(mask: np.ndarray, q: np.ndarray, area: float) -> float:
    """用格林公式计算掩膜与四边形的连续交面积，包括非整数边界和遮挡孔。"""
    import numpy as np

    h, w = mask.shape
    left, top = (max(0, floor(v)) for v in q.min(axis=0))
    right, bottom = (min(n, ceil(v)) for n, v in zip((w, h), q.max(axis=0), strict=True))
    if left >= right or top >= bottom:
        return 0.0
    region = mask[top:bottom, left:right]
    if not region.any():
        return 0.0
    points = q.astype(np.float64) - (left, top)
    h, w = region.shape
    if region.all() and (points >= 0).all() and (points <= (w, h)).all():
        return 1.0
    # F(x,y) 为当前行从左界到 x 的可见长度。∂F/∂x = mask，面积为 ∮ F dy。
    # 每越过一条像素网格线分一次段，段内 F 为线性函数，中点值即可精确积分。
    prefix = np.zeros((h, w + 1), dtype=np.int32)
    np.cumsum(region, axis=1, out=prefix[:, 1:])
    total = 0.0
    for i, end in enumerate(points):
        x, y = points[i - 1]
        dx, dy = end - points[i - 1]
        if not dy:
            continue
        cuts = [(np.arange(h + 1) - y) / dy]
        if dx:
            cuts.append((np.arange(w + 1) - x) / dx)
        crossings = np.concatenate(cuts)
        t = np.sort(np.r_[0.0, crossings[(crossings > 0) & (crossings < 1)], 1.0])
        mid = (t[1:] + t[:-1]) / 2
        rows = np.floor(y + mid * dy)
        inside = (rows >= 0) & (rows < h)
        rows = rows[inside].astype(np.intp)
        xx = np.clip(x + mid[inside] * dx, 0, w)
        cols = np.minimum(xx.astype(np.intp), w - 1)
        lengths = prefix[rows, cols] + (xx - cols) * region[rows, cols]
        total += dy * float(np.dot(lengths, np.diff(t)[inside]))
    # dy 是 NumPy 标量，部分遮挡时也要向业务层返回原生 float。
    return float(min(1.0, abs(total) / area))


def _rectify(pixels: np.ndarray, q: np.ndarray) -> Image.Image:
    """从原图采样，保持 RGB 和顶点绕向，像素边界坐标转换到 OpenCV 的中心坐标。"""
    import cv2
    import numpy as np

    if cv2.contourArea(q, oriented=True) < 0:
        q = q[::-1]
    edges = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edges, axis=1)
    first = max(range(4), key=lambda i: (edges[i, 0] / lengths[i], -q[i, 1], -q[i, 0]))
    points = np.roll(q, -first, axis=0)
    sides = np.roll(lengths, -first)
    width, height = (max(1, round(float(max(sides[i::2])))) for i in range(2))
    target = np.array([(0, 0), (width, 0), (width, height), (0, height)], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(points - 0.5, target - 0.5)
    patch = cv2.warpPerspective(pixels, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(patch)


def _resolve(
    image: Image.Image,
    candidates: list[LogoCandidate],
    threshold: float,
    *,
    edge_review: bool = False,
) -> tuple[LogoCandidate, ...]:
    """仅抑制跨切片重复，完整框优先于被截断的高分框。"""
    import numpy as np

    from pitchside_ads.eval.logo_obb import quad_iou

    if not candidates:
        return ()
    candidates.sort(key=lambda item: (bool(item.reasons), -item.score))
    quads = np.asarray([c.quad for c in candidates], dtype=np.float32).reshape(-1, 4, 2)
    lo, hi = quads.min(axis=1), quads.max(axis=1)
    tiles = np.asarray([c.tile_index for c in candidates])
    kept = np.zeros(len(candidates), dtype=bool)
    pixels = None
    for i, item in enumerate(candidates):
        # 外接框只用于快速排除不相交项，去重判据始终是四边形 IoU。
        possible = kept & (tiles != item.tile_index)
        possible &= (hi > lo[i]).all(axis=1) & (lo < hi[i]).all(axis=1)
        for j in np.flatnonzero(possible):
            if quad_iou(quads[i], quads[j]) >= threshold:
                candidates[i] = replace(
                    item, reasons=(*item.reasons, "duplicate"), duplicate_of=int(j)
                )
                break
        else:
            kept[i] = True
            if edge_review and item.reasons == ("tile_edge",):
                # 原图中仍完整且通过覆盖检查。只供复核，不能自动归属。
                item = replace(item, reasons=(), review_reason="tile_edge")
            if not item.reasons:
                if pixels is None:
                    pixels = np.asarray(image)
                candidates[i] = replace(item, patch=_rectify(pixels, quads[i]))
    return tuple(candidates)


@STAGES.register(
    "board-logos",
    description="可见栏面切片、标志回映去重与透视裁正",
    requires=("numpy", "cv2"),
    extra="infer",
)
class BoardLogos:
    """按帧复用已校准的 OBB 预测器。几何默认值只供试跑，见 docs/football-cascade.md。"""

    def __init__(
        self,
        *,
        min_area: int = 64,
        min_side: int = 4,
        tile_size: int = 960,
        overlap: float = 0.25,
        max_tiles: int = 16,
        min_coverage: float = 0.70,
        duplicate_iou: float = 0.50,
        edge_recheck: bool = False,
        edge_review: bool = False,
        detail_recheck: bool = False,
        detail_min_aspect: float = 3.0,
        context_pixels: int = 0,
        scoreboard: dict | None = None,
        marks_sha256: str | None = None,
        marks_file: str | None = None,
        match_marks: bool = False,
    ) -> None:
        if type(match_marks) is not bool or (match_marks and not marks_sha256):
            raise ConfigError("本场模板识别需要指定图库摘要")
        self.match_marks = match_marks
        self.marks = None
        self.support: set[str] = set()
        if marks_sha256 is not None:
            import os
            from pathlib import Path

            from pitchside_ads.football.mark_search import MarkSearch

            path = marks_file or os.environ.get("PITCHSIDE_FOOTBALL_MARKS")
            if not path or not isinstance(marks_sha256, str):
                raise ConfigError("须配置本机商业标志图库")
            self.marks = MarkSearch(Path(path), marks_sha256)
        self.scoreboard = None
        if scoreboard is not None:
            if not isinstance(scoreboard, dict):
                raise ConfigError("比分条配置须为字典")
            params = STAGES.check_params("scoreboard", scoreboard, where="board-logos")
            self.scoreboard = STAGES.get("scoreboard")(**params)
        if type(edge_recheck) is not bool or type(edge_review) is not bool:
            raise ConfigError("边缘复检开关须为布尔值")
        self.edge_recheck = edge_recheck
        self.edge_review = edge_review
        if type(detail_recheck) is not bool:
            raise ConfigError("细长栏面补检开关须为布尔值")
        if (
            type(detail_min_aspect) not in (float, int)
            or not isfinite(detail_min_aspect)
            or detail_min_aspect < 2
        ):
            raise ConfigError("细长栏面补检的长短边比须为有限数且至少为 2")
        self.detail_recheck = detail_recheck
        self.detail_min_aspect = detail_min_aspect
        if any(type(n) is not int or n <= 0 for n in (min_area, min_side, tile_size, max_tiles)):
            raise ConfigError("栏面面积、最短边、窗口大小和数量上限须为正整数")
        if type(context_pixels) is not int or not 0 <= context_pixels <= tile_size:
            raise ConfigError("上下文宽度须为非负整数且不能超过窗口大小")
        self.context_pixels = context_pixels
        if tile_size < min_side:
            raise ConfigError("窗口大小不能小于最短边")
        if (
            any(type(v) not in (float, int) for v in (overlap, min_coverage, duplicate_iou))
            or not 0 <= overlap < 1
            or not 0 < min_coverage <= 1
            or not 0 < duplicate_iou <= 1
        ):
            raise ConfigError("重叠比例须在 [0,1)，覆盖与去重阈值须在 (0,1]")
        self.min_area, self.min_side = min_area, min_side
        self.tile_size, self.overlap, self.max_tiles = tile_size, overlap, max_tiles
        self.min_coverage, self.duplicate_iou = min_coverage, duplicate_iou

    def _windows(self, mask: np.ndarray) -> tuple[list[tuple[Rect, Rect]], int, int]:
        """返回（切片框、所属连通域外接框）。先算窗口总数，超预算的窗口不展开。"""
        import cv2
        import numpy as np

        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        stats = stats[1:]
        valid = (stats[:, 4] >= self.min_area) & (stats[:, 2:4] >= self.min_side).all(axis=1)
        ignored = int((~valid).sum())
        stats = stats[valid]
        size = min(self.tile_size, max(mask.shape))
        step = max(1, floor(size * (1 - self.overlap)))
        spans = np.maximum(0, stats[:, 2:4].max(axis=1) - size)
        counts = 1 + (spans + step - 1) // step
        planned = int(counts.sum(dtype=np.int64))
        windows = []
        order = np.lexsort((stats[:, 0], stats[:, 1], -stats[:, 4]))
        for i in order[: self.max_tiles]:
            x, y, w, h, _ = map(int, stats[i])
            board = (x, y, x + w, y + h)
            n = int(counts[i])
            for k in range(min(n, self.max_tiles - len(windows))):
                shift = k * int(spans[i]) // max(1, n - 1)
                if w >= h:
                    tile = (x + shift, y, x + shift + min(w, size), y + h)
                else:
                    tile = (x, y + shift, x + w, y + shift + min(h, size))
                windows.append((tile, board))
            if len(windows) == self.max_tiles:
                break
        return windows, ignored, planned - len(windows)

    def match_template(self, item: LogoCandidate):
        from pitchside_ads.football.plugins.brand_dino import BrandMatch

        if not self.match_marks or not item.template_hint or item.template_score is None:
            return BrandMatch("weak_template")
        if item.reasons or item.review_reason or item.patch is None:
            return BrandMatch("edge_review")
        return BrandMatch("matched", brand_id=item.template_hint, score=item.template_score)

    def _candidate(
        self, row: dict, index: int, tile: Rect, board: Rect, mask: np.ndarray
    ) -> LogoCandidate:
        import cv2
        import numpy as np

        from pitchside_ads.eval.logo_obb import _quad

        score = row["score"]
        if type(score) not in (float, int) or not 0 <= score <= 1:
            raise ConfigError("标志置信度无效")
        points = row["quad"]
        if len(points) != 8:
            raise ConfigError("标志预测须提供原始四角点")
        mapped = tuple(float(v) + tile[i % 2] for i, v in enumerate(points))
        q = _quad(mapped)
        area = cv2.contourArea(q)
        coverage = _coverage(mask, q, area)
        reasons = []
        if coverage < self.min_coverage:
            reasons.append("low_coverage")
        h, w = mask.shape
        x1, y1 = q.min(axis=0)
        x2, y2 = q.max(axis=0)
        if x1 < 0 or x2 > w or y1 < 0 or y2 > h:
            reasons.append("outside_frame")
        if (
            x1 < tile[0]
            or y1 < tile[1]
            or x2 > tile[2]
            or y2 > tile[3]
            or any(v == tile[i] and tile[i] != board[i] for i, v in enumerate((x1, y1, x2, y2)))
        ):
            reasons.append("tile_edge")
        sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
        if min(sides) < self.min_side or area < self.min_side * float(max(sides)):
            reasons.append("too_small")
        return LogoCandidate(index, mapped, float(score), coverage, tuple(reasons))

    def _verified_marks(
        self, image, mask, predictor, windows, resolved, rect, supplemental, searches
    ):
        from functools import cache

        import numpy as np

        from pitchside_ads.eval.logo_obb import _quad, quad_iou

        points = cache(_quad)

        pixels = np.asarray(image)
        accepted = []
        weak = {}
        names = set()
        targets = []
        for index, (tile, board) in enumerate(windows):
            x, y, r, b = tile
            if r - x < 2 * (b - y):
                continue
            hits = (
                searches[index].result()
                if index in searches
                else self.marks.search(
                    pixels[y:b, x:r],
                    mask[y:b, x:r],
                    self.support,
                    reject_conflicts=self.match_marks,
                )
            )
            for strength, name, q, strong in hits:
                mapped = tuple(v + tile[k % 2] for k, v in enumerate(q))
                if rect and _center_in(mapped, rect):
                    continue
                targets.append((strength, name, mapped, strong, index, board))
        # Retain real calibrated OBB scores. A template alone cannot authorize a box.
        for strength, name, quad, strong, _index, board in sorted(targets, reverse=True):
            ref = points(quad)
            if self.match_marks and any(
                alt_strong and alt_name != name and quad_iou(ref, points(alt_quad)) > 0.28
                for _, alt_name, alt_quad, alt_strong, _, _ in targets
            ):
                continue
            if any(quad_iou(ref, points(c.quad)) > 0.28 for c in accepted):
                continue

            def agrees(c, ref=ref, compound=strong and strength >= 0.82):
                if c.reasons:
                    return False
                detected = points(c.quad)
                overlap = quad_iou(ref, detected)
                # An OBB sometimes encloses only the word beside the emblem.
                return overlap >= 0.65 or (
                    compound and overlap >= 0.42 and quad_iou(detected, ref, crowd=True) >= 0.88
                )

            found = next((c for c in resolved if c.patch is not None and agrees(c)), None)
            if found is None and len(windows) < self.max_tiles:
                left, t = ref.min(axis=0).astype(int)
                r, b = ref.max(axis=0).astype(int)
                pad = max(8, int(b - t))
                roi = (
                    max(0, int(left) - pad),
                    max(0, int(t) - pad),
                    min(image.width, int(r) + pad),
                    min(image.height, int(b) + pad),
                )
                idx = len(windows)
                windows.append((roi, board))
                crop = image.crop(roi)
                for raw in predictor.predict(crop, crop.size):
                    c = self._candidate(raw, idx, roi, board, mask)
                    if agrees(c):
                        found = c
                        break
            if found is not None:
                # Clip evidence to the independently localized wordmark, never the slogan.
                tile = windows[found.tile_index][0]
                local = tuple(v - tile[k % 2] for k, v in enumerate(quad))
                item = self._candidate(
                    {"quad": local, "score": found.score}, found.tile_index, tile, board, mask
                )
                if not item.reasons:
                    accepted.append(
                        replace(
                            item,
                            patch=_rectify(pixels, ref),
                            review_reason=found.review_reason,
                            template_hint=name if strong else None,
                            template_score=strength if strong and self.match_marks else None,
                        )
                    )
                    if strong:
                        names.add(name)
                    elif self.match_marks and not found.review_reason:
                        weak[len(accepted) - 1] = name
        if weak:
            from pitchside_ads.football.mark_search import repeated_score

            # Freeze anchors before recovery so a weak patch can never promote another.
            anchors = [
                (i, c)
                for i, c in enumerate(accepted)
                if c.template_hint and not c.review_reason and c.template_score >= 0.82
            ]
            for i, name in weak.items():
                item = accepted[i]
                scores = [
                    (score, j, anchor)
                    for j, anchor in anchors
                    if quad_iou(points(item.quad), points(anchor.quad)) == 0
                    and (score := repeated_score(item.patch, anchor.patch)) is not None
                ]
                if {a.template_hint for _, _, a in scores} == {name}:
                    score, j, anchor = max(scores)
                    accepted[i] = replace(
                        item,
                        template_hint=name,
                        template_score=min(score, anchor.template_score),
                        template_anchor=j,
                    )
        if not supplemental:
            self.support = names
        return tuple(accepted)

    def __call__(
        self,
        image: Image.Image,
        mask: np.ndarray,
        predictor: CalibratedPredictor,
        *,
        excluded_rect: Rect | None = None,
        supplemental: bool = False,
    ) -> LogoFrame:
        try:
            import cv2  # noqa: F401
            import numpy as np
        except ImportError as exc:
            raise ConfigError(
                "栏内标志定位需要 NumPy 和 OpenCV", hint="uv sync --extra infer"
            ) from exc

        if not isinstance(image, Image.Image) or image.mode != "RGB" or min(image.size) < 1:
            raise ConfigError("需要非空的 Pillow RGB 原帧")
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != bool
            or mask.shape != (image.height, image.width)
        ):
            raise ConfigError("可见掩膜须为与原帧同高宽的二维 bool 数组")
        if getattr(predictor, "task", None) != "obb":
            raise ConfigError("需要已校准的标志 OBB 预测器")
        rect = excluded_rect
        if rect is None and self.scoreboard:
            rect = self.scoreboard(image)
            if rect and self.scoreboard.before_inference:
                image = image.copy()
                image.paste((128, 128, 128), rect)
                x, y, right, bottom = rect
                mask = mask.copy()
                mask[y:bottom, x:right] = False
        windows, ignored, skipped = self._windows(mask)
        if self.match_marks and windows:
            from concurrent.futures import ThreadPoolExecutor

            # Search independent strips while the GPU runs OBB. Consume in tile order.
            with ThreadPoolExecutor(max_workers=min(4, len(windows))) as pool:
                return self._detect(
                    image, mask, predictor, rect, supplemental, windows, ignored, skipped, pool
                )
        return self._detect(
            image, mask, predictor, rect, supplemental, windows, ignored, skipped, None
        )

    def _detect(self, image, mask, predictor, rect, supplemental, windows, ignored, skipped, pool):
        import numpy as np

        searches = {}
        pixels = np.asarray(image) if pool else None
        detail = self.detail_recheck and supplemental
        cores = windows.copy() if detail else []
        candidates = []
        retry = []
        for i, (core, board) in enumerate(windows):
            tile = core
            if pad := self.context_pixels:
                tile = (
                    max(0, core[0] - pad),
                    max(0, core[1] - pad),
                    min(image.width, core[2] + pad),
                    min(image.height, core[3] + pad),
                )
                windows[i] = (tile, board)
            if pool:
                x, y, r, b = tile
                if r - x >= 2 * (b - y):
                    searches[i] = pool.submit(
                        self.marks.search,
                        pixels[y:b, x:r],
                        mask[y:b, x:r],
                        frozenset(self.support),
                        reject_conflicts=True,
                    )
            crop = image.crop(tile)
            edge = []
            for row in predictor.predict(crop, crop.size):
                item = self._candidate(row, i, tile, board, mask)
                if pad and not _center_in(item.quad, core):
                    continue
                candidates.append(item)
                if self.edge_recheck and item.reasons == ("tile_edge",):
                    edge.append(item.quad)
            if edge:
                x, y, right, bottom = tile
                padded = (
                    max(0, x - 16),
                    max(0, y - 16),
                    min(image.width, right + 16),
                    min(image.height, bottom + 16),
                )
                if padded != tile:
                    retry.append((padded, board, edge, core))
        if retry:
            from pitchside_ads.eval.logo_obb import _quad, quad_iou

            for tile, board, edge, core in retry:
                if len(windows) >= self.max_tiles:
                    skipped += 1
                    continue
                i = len(windows)
                windows.append((tile, board))
                crop = image.crop(tile)
                targets = [_quad(q) for q in edge]
                for row in predictor.predict(crop, crop.size):
                    item = self._candidate(row, i, tile, board, mask)
                    if self.context_pixels and not _center_in(item.quad, core):
                        continue
                    if not item.reasons and any(
                        quad_iou(_quad(item.quad), q) >= 0.5 for q in targets
                    ):
                        candidates.append(item)
        if rect:
            candidates = [
                replace(item, reasons=(*item.reasons, "scoreboard"))
                if _center_in(item.quad, rect)
                else item
                for item in candidates
            ]
        resolved = _resolve(image, candidates, self.duplicate_iou, edge_review=self.edge_review)
        if detail:
            # 仅补检阶段可达。先完成普通窗口和边缘复检，不能挤占原有预算。
            extra = []
            wide = set()
            for core, board in cores:
                w, h = core[2] - core[0], core[3] - core[1]
                if max(w, h) < self.detail_min_aspect * min(w, h):
                    continue
                if max(board[2] - board[0], board[3] - board[1]) >= 2 * self.tile_size:
                    if board in wide:
                        continue
                    wide.add(board)
                    core = board
                    views, omitted = _wide_detail_views(
                        board, mask, self.tile_size, self.overlap, self.max_tiles - len(windows)
                    )
                    skipped += omitted
                else:
                    if any(c.patch is not None and _center_in(c.quad, core) for c in resolved):
                        continue
                    views = _detail_views(core, image.size)
                for tile in views:
                    if len(windows) >= self.max_tiles:
                        skipped += 1
                        continue
                    i = len(windows)
                    windows.append((tile, board))
                    crop = image.crop(tile)
                    for row in predictor.predict(crop, crop.size):
                        item = self._candidate(row, i, tile, board, mask)
                        if item.reasons or not _center_in(item.quad, core):
                            continue
                        if rect and _center_in(item.quad, rect):
                            continue
                        extra.append(item)
            if extra:
                resolved += _resolve(image, extra, self.duplicate_iou)
        if self.marks is not None:
            resolved = self._verified_marks(
                image, mask, predictor, windows, resolved, rect, supplemental, searches
            )
        return LogoFrame(
            tuple(tile for tile, _ in windows),
            resolved,
            ignored,
            skipped,
        )

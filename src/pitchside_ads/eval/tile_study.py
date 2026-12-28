"""按原图核对标志候选。未标注区域没有负例含义。"""

from collections import Counter

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.logo_obb import _quad, quad_iou
from pitchside_ads.football.plugins.board_logos import _coverage


def board_variants(image, predictor, visibility, *, flip=False):
    """仅用于验证。只有原图先通过面积门槛才付出镜像复检开销。"""
    import numpy as np
    from PIL import Image

    def predict(frame):
        mask = predictor.predict(frame, frame.size)
        if mask.dtype != bool or mask.shape != (frame.height, frame.width):
            raise ConfigError("需要原图大小的二值栏面")
        return mask

    original = predict(image)
    if not visibility(int(original.sum()), original.size):
        original = np.zeros_like(original)
    if not flip:
        return {"baseline": original}
    if not original.any():
        return dict(baseline=original, consistent=original, union=original)
    other = predict(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))[:, ::-1]
    if not visibility(int((original & other).sum()), original.size):
        empty = np.zeros_like(original)
        return dict(baseline=original, consistent=empty, union=empty)
    return dict(baseline=original, consistent=original, union=original | other)


def evaluate_frame(truth, regions, mask, result, *, min_coverage):
    """按置信度做四角形一对一匹配，输出每个目标的可见性与切片情况。"""
    import cv2

    quads = [_quad(points) for points in truth]
    if not quads or not regions:
        raise ConfigError("需要已标注的原图区域和四角点")
    targets = []
    for points, quad in zip(truth, quads, strict=True):
        left, top = quad.min(axis=0)
        right, bottom = quad.max(axis=0)

        def contained(rect, bounds=(left, top, right, bottom)):
            x, y, r, b = rect
            return bool(x <= bounds[0] and y <= bounds[1] and r >= bounds[2] and b >= bounds[3])

        if not any(map(contained, regions)):
            raise ConfigError("真值超出标注区域")
        targets.append(
            dict(
                quad=points,
                coverage=float(_coverage(mask, quad, cv2.contourArea(quad))),
                tiles=[i for i, t in enumerate(result.tiles) if contained(t)],
                hit=None,
            )
        )
    detections = []
    counts = Counter(tp=0, fp=0, outside=0, review=0)
    for item in sorted(result.candidates, key=lambda c: -c.score):
        if item.patch is None:
            continue
        quad = _quad(item.quad)
        matches = [(quad_iou(quad, q), i) for i, q in enumerate(quads) if targets[i]["hit"] is None]
        iou, index = max(matches, default=(0, None))
        if iou >= 0.5:
            targets[index]["hit"] = len(detections)
            status = "tp"
        else:
            x, y = quad.mean(axis=0)
            status = "fp" if any(a <= x < c and b <= y < d for a, b, c, d in regions) else "outside"
        counts[status] += 1
        counts["review"] += int(item.review_reason is not None)
        detections.append(
            dict(
                quad=item.quad,
                score=item.score,
                status=status,
                review=item.review_reason,
                tile=item.tile_index,
            )
        )
    counts.update(
        gt=len(targets),
        fn=len(targets) - counts["tp"],
        contained=sum(bool(t["tiles"]) for t in targets),
        covered=sum(t["coverage"] >= min_coverage for t in targets),
        windows=len(result.tiles),
        skipped=result.skipped_tiles,
    )
    return dict(counts=dict(counts), targets=targets, detections=detections, tiles=result.tiles)


def summarize(frames):
    if not frames:
        raise ConfigError("缺少验证帧")
    totals = Counter()
    games = {}
    for frame in frames:
        totals.update(frame["counts"])
        games.setdefault(frame["match"], Counter()).update(frame["counts"])
    return dict(total=dict(totals), games={k: dict(v) for k, v in games.items()})

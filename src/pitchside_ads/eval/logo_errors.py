"""单类标志错误诊断。只消费已核验的原生四角点记录；测试只返回分场汇总。"""

from __future__ import annotations

from collections import Counter
from statistics import mean, stdev

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.eval.logo_obb import _best_f1, _game_id, _quad, quad_iou
from pitchside_ads.eval.metrics import ImageMatch

BINS = {
    "angle_deg": ["aspect_lt2", "lt5", "5_to_lt15", "ge15"],
    "long_px": ["le128", "gt128_to_256", "gt256_to_512", "gt512"],
    "short_px": ["lt32", "32_to_lt64", "ge64"],
}
FN = ("competition", "below_threshold", "poor_localization", "no_nearby_active")
FP = ("duplicate", "poor_localization", "background")


def _groups(q, scale):
    import cv2

    _, (w, h), angle = cv2.minAreaRect(q)
    if h > w:
        w, h, angle = h, w, angle + 90
    tilt = abs((angle + 90) % 180 - 90)
    a = 0 if w < 2 * h else 1 + int(tilt >= 5) + int(tilt >= 15)
    return (
        BINS["angle_deg"][a],
        BINS["long_px"][sum(w * scale > x for x in (128, 256, 512))],
        BINS["short_px"][sum(h * scale >= x for x in (32, 64))],
    )


def _assign(matrix, n, level):
    # 沿用归档的稳定分数顺序。IoU 完全相同时匹配靠后的可用真值。
    used = {}
    for d, overlaps in enumerate(matrix[:n]):
        best = max(
            ((v, g) for g, v in enumerate(overlaps) if v >= level and g not in used), default=None
        )
        if best is not None:
            used[best[1]] = d
    return used


def _counts(events):
    z = Counter(r["reason"] for r in events)
    hits = [r["iou50"] for r in events if r["iou50"] is not None]
    n = len(events)
    n75 = sum(r["hit75"] for r in events)
    return {
        "gt": n,
        "tp50": len(hits),
        "fn50": n - len(hits),
        "tp75": n75,
        "recall50": len(hits) / n if n else None,
        "recall75": n75 / n if n else None,
        "mean_iou_tp50": mean(hits) if hits else None,
        "misses": {k: z[k] for k in FN},
    }


def diagnose(rows, sizes, threshold, imgsz):
    """按真值分组，只报召回。误报按预测分组，仅与对应场次的预测总数比较。"""
    truth, fp, images = [], [], Counter()
    for row in rows:
        sid = row["image"]
        game = _game_id(sid)
        images[game] += 1
        if any(o["ignored"] for o in row["ground_truth"]):
            raise ConfigError("仅支持无忽略项的单类 YOLO 标签")
        gts = [_quad(g["quad"]) for g in row["ground_truth"]]
        ds = row["detections"]
        scores = [d["score"] for d in ds]
        if scores != sorted(scores, reverse=True):
            raise ConfigError("预测未排序")
        n = sum(s >= threshold for s in scores)
        matrix = [[quad_iou(q, g) for g in gts] for q in map(_quad, [d["quad"] for d in ds])]
        hit = _assign(matrix, n, 0.5)
        high = _assign(matrix, n, 0.75)
        found = set(hit.values())
        if (len(hit), n - len(hit), len(gts) - len(hit)) != (row["tp"], row["fp"], row["fn"]):
            raise ConfigError(f"{sid} 匹配统计不符")
        for d in range(n):
            if ds[d]["match50"] != ("tp" if d in found else "fp"):
                raise ConfigError(f"{sid} 匹配顺序不符")
            if d not in found:
                best = max(matrix[d], default=0.0)
                reason = (
                    "duplicate"
                    if best >= 0.5
                    else "poor_localization"
                    if best >= 0.1
                    else "background"
                )
                fp.append(
                    dict(
                        image=sid,
                        game=game,
                        rank=d + 1,
                        score=scores[d],
                        best_iou=best,
                        reason=reason,
                    )
                )
        for g, q in enumerate(gts):
            near = max((r[g] for r in matrix[:n]), default=0.0)
            low = max((r[g] for r in matrix[n:]), default=0.0)
            if g in hit:
                reason = "tp"
            elif near >= 0.5:
                reason = "competition"
            elif low >= 0.5:
                reason = "below_threshold"
            else:
                reason = "poor_localization" if near >= 0.1 else "no_nearby_active"
            groups = dict(zip(BINS, _groups(q, imgsz / max(sizes[sid])), strict=True))
            truth.append(
                dict(
                    image=sid,
                    game=game,
                    gt_index=g + 1,
                    reason=reason,
                    hit75=g in high,
                    iou50=matrix[hit[g]][g] if g in hit else None,
                    best_active_iou=near,
                    best_inactive_iou=low,
                    **groups,
                )
            )

    def scene(game):
        counts = _counts([r for r in truth if game is None or r["game"] == game])
        false = Counter(x["reason"] for x in fp if game is None or x["game"] == game)
        p = counts["tp50"] + false.total()
        return {
            **counts,
            "images": sum(images.values()) if game is None else images[game],
            "predictions": p,
            "fp50": false.total(),
            "fp_types": {k: false[k] for k in FP},
            "precision50": counts["tp50"] / p if p else None,
        }

    return {
        "threshold": threshold,
        "all": scene(None),
        "games": {k: scene(k) for k in sorted(images)},
        "by_gt": _by_gt(truth),
        "objects": truth,
        "false_positives": fp,
    }


def _by_gt(truth):
    return {
        key: {b: _counts([r for r in truth if r[key] == b]) for b in bins}
        for key, bins in BINS.items()
    }


def holdout_summary(rows, sizes, report):
    """仅由核验器在复核完整冻结归档后调用。按比赛汇总，不返回逐图和逐框明细。"""
    result = diagnose(rows, sizes, report["threshold"], report["imgsz"])
    games = result["games"]
    if games.keys() != report["by_game"].keys():
        raise ConfigError("诊断与测试归档的比赛集合不符")
    for game, counts in games.items():
        archived = report["by_game"][game]
        if (counts["images"], counts["tp50"], counts["fp50"], counts["fn50"]) != (
            archived["images"],
            archived["tp"],
            archived["fp"],
            archived["fn"],
        ):
            raise ConfigError(f"比赛 {game} 诊断与测试归档计数不符")
        counts["by_gt"] = _by_gt([r for r in result["objects"] if r["game"] == game])
    return {
        "schema": "logo-holdout-errors-v1",
        "all": result["all"],
        "games": games,
        "by_gt": result["by_gt"],
    }


def _operating_point(tp, fp, fn):
    divisor = 2 * tp + fp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "F1": 2 * tp / divisor if divisor else None,
    }


def validation_transfer(rows, threshold):
    """在已复核的验证集内逐场留出。只诊断校准敏感性，不参与选择。"""
    grouped = {}
    seen = set()
    for row in rows:
        name = row["image"]
        if name in seen or not name.startswith("val/"):
            raise ConfigError("阈值迁移只接收不同的验证图片")
        seen.add(name)
        game = _game_id(name)
        gt = row["ground_truth"]
        ds = row["detections"]
        if any(g["ignored"] for g in gt) or any(d["match50"] not in ("tp", "fp") for d in ds):
            raise ConfigError("逐场校准诊断不接受忽略项")
        # 完整排序已逐四边形重算。留出整场不影响各帧内的一对一匹配。
        grouped.setdefault(game, []).append(
            ImageMatch(
                [d["score"] for d in ds],
                [[d["match50"] == "tp" for d in ds]],
                [[False] * len(ds)],
                len(gt),
            )
        )
    all_matches = [m for matches in grouped.values() for m in matches]
    if _best_f1(all_matches) != threshold:
        raise ConfigError("全验证集阈值不符")

    def score(matches, cut):
        tp = fp = 0
        for m in matches:
            for v, hit in zip(m.scores, m.tp[0], strict=True):
                if v >= cut:
                    tp += int(hit)
                    fp += int(not hit)
        return _operating_point(tp, fp, sum(m.gt_count for m in matches) - tp)

    folds = {}
    for game, matches in sorted(grouped.items()):
        others = [m for k, items in grouped.items() if k != game for m in items]
        # 没有其他比赛或其他场无正确定位时，不能回退到包含本场的全量阈值。
        cut = _best_f1(others) if any(any(m.tp[0]) for m in others) else None
        folds[game] = {
            "calibrated_on": sorted(set(grouped) - {game}),
            "threshold": cut,
            "images": len(matches),
            "pooled": score(matches, threshold),
            "transferred": score(matches, cut) if cut is not None else None,
        }
    pooled = score(all_matches, threshold)
    total = None
    if all(f["transferred"] is not None for f in folds.values()):
        total = _operating_point(
            *(sum(f["transferred"][k] for f in folds.values()) for k in ("tp", "fp", "fn"))
        )
    return {"pooled": pooled, "transferred": total, "folds": folds}


def compare(results):
    """每种子各算一次，只对相同真值的召回计算均值与样本标准差。"""
    if set(results) != set(SEEDS):
        raise ConfigError("需要 42、137、2026 三个不同种子")

    def stats(items):
        totals = {r["gt"] for r in items}
        if len(totals) != 1:
            raise ConfigError("真值数不同")
        n = totals.pop()
        summary = {"gt_per_seed": n}
        for name in ("recall50", "recall75"):
            vals = [r[name] for r in items]
            summary[name] = {"mean": mean(vals), "sample_sd": stdev(vals)} if n else None
        return summary

    runs = [results[s] for s in SEEDS]
    r = runs[0]
    by_gt = {
        k: {b: stats([s["by_gt"][k][b] for s in runs]) for b in bins} for k, bins in BINS.items()
    }
    games = {game: stats([s["games"][game] for s in runs]) for game in r["games"]}
    return {
        "all": stats([s["all"] for s in runs]),
        "games": games,
        "by_gt": by_gt,
        "seeds": results,
    }

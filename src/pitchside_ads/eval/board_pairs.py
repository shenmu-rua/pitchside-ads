"""三种子验证预测的配对比较。只接收原始索引图和入选的二值并集。"""

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval import board_geometry as geometry

SCHEMA = "soccernet-board-pairs-v1"
DEFAULT_SEED = 20261226
DEFAULT_DRAWS = 10_000
SIDES = ("baseline", "candidate")
CHANGES = ("recovered_fn", "introduced_fn", "removed_fp", "introduced_fp")


def _average(values):
    return {"by_seed": values.tolist(), "mean": float(values.mean())}


def _interval(hit, union, draws, seed):
    """每个多项分布样本为各帧出现次数。六个模型共用同一个样本。"""
    _, np = geometry._libraries()
    n = len(hit)
    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1 / n)
    values = np.empty(draws)
    # 每个模型分别取总交 / 总并，再对配对差求三种子算术平均。
    for start in range(0, draws, 1024):
        size = min(draws - start, 1024)
        counts = rng.multinomial(n, probabilities, size=size)
        iou = (counts @ hit.reshape(n, 6)) / (counts @ union.reshape(n, 6))
        values[start : start + size] = (iou[:, 3:] - iou[:, :3]).mean(axis=1)
    return np.quantile(values, [0.025, 0.975], method="linear").tolist()


def _scene(table, flips, draws, seed):
    if len(table) == 0:
        return None
    # 帧、组、种子、字段。最后一轴为 TP、并集、FN、背景 FP、球网 FP、遮挡 FP。
    hit, union = table[..., 0], table[..., 1]
    scores = hit.sum(0) / union.sum(0)
    per_frame = hit / union
    diff = per_frame[:, 1] - per_frame[:, 0]
    out = {
        "frames": len(hit),
        "global_iou_delta": _average(scores[1] - scores[0]),
        "frame_iou_delta": _average(diff.mean(0)),
        "global_iou_delta_percentile95": _interval(hit, union, draws, seed),
        "improved_frames_by_seed": (diff > 0).sum(0).tolist(),
        "mean_improved_frames": int((diff.mean(1) > 0).sum()),
        "all_improved_frames": int((diff > 0).all(1).sum()),
        "all_declined_frames": int((diff < 0).all(1).sum()),
        "pixel_changes": {
            key: _average(count) for key, count in zip(CHANGES, flips.sum(0).T, strict=True)
        },
    }
    for i, side in enumerate(SIDES):
        total = table[:, i].sum(0)
        out[side] = {
            "global_iou": _average(scores[i]),
            "mean_frame_iou": _average(per_frame[:, i].mean(0)),
            "intersection": _average(total[:, 0]),
            "union": _average(total[:, 1]),
            "false_negative_pixels": _average(total[:, 2]),
            "false_positive_pixels": _average(total[:, 3:].sum(1)),
            "background_fp": _average(total[:, 3]),
            "net_fp": _average(total[:, 4]),
            "occlusion_fp": _average(total[:, 5]),
        }
    return out


def _segments(regions, hits, names):
    _, np = geometry._libraries()
    frame, cid, x, y, w, h, area, angle, elongated, net, side, frame_width = regions.T
    area = area.astype(np.int64)
    large = area >= geometry.MIN_LARGE
    oblique = (area >= geometry.MIN_AREA) & (angle >= 8) & (elongated > 0)
    side_strip = large & oblique & (side > 0)
    short = 4 * w < frame_width
    groups = {
        "width_under_128": w < 128,
        "width_from_512": w >= 512,
        "large": large,
        "large_net": large & (net > 0),
        "oblique": oblique,
        "large_oblique": large & oblique,
        "large_oblique_side": side_strip,
        "large_oblique_side_short": side_strip & short,
        "large_oblique_side_long": side_strip & ~short,
        "hard_net": (area >= geometry.MIN_AREA) & (w < 4 * h) & (net > 0),
    }
    low = (2 * hits < area[:, None, None]).all(2)
    zero = (hits == 0).all(2)
    out = {}
    for group, take in groups.items():
        target = int(area[take].sum())
        result = {
            "components": int(take.sum()),
            "frames": len(np.unique(frame[take])),
            "target_pixels": target,
            "both_groups_low": int((take & low.all(1)).sum()),
        }
        for i, name in enumerate(SIDES):
            below = take & low[:, i]
            inside = hits[take, i].sum(0)
            result[name] = {
                "pixel_recall": _average(inside / target) if target else None,
                "false_negative_pixels": _average(target - inside),
                "missed_by_seed": (hits[take, i] == 0).sum(0).tolist(),
                "joint_missed": int((take & zero[:, i]).sum()),
                "joint_low": int(below.sum()),
                "joint_low_pixels": int(area[below].sum()),
                "joint_low_fn": _average(area[below].sum() - hits[below, i].sum(0)),
            }
        out[group] = result

    def detail(j):
        return {
            "image": names[int(frame[j])],
            "component_id": int(cid[j]),
            "box_xywh": [int(z[j]) for z in (x, y, w, h)],
            "target_pixels": int(area[j]),
            "net_frame": bool(net[j]),
            "touches_side": bool(side[j]),
            "angle_degrees": float(angle[j]),
            "elongated": bool(elongated[j]),
            **{name: (hits[j, i] / area[j]).tolist() for i, name in enumerate(SIDES)},
        }

    return {
        "components": out,
        "joint_low_large": [detail(j) for j in np.flatnonzero(large & low.any(1))],
        # 全部贴边大斜条都保留，避免模型改善后明细里的对照块消失。
        "large_oblique_side_details": [
            {**detail(j), "short": bool(short[j])} for j in np.flatnonzero(side_strip)
        ],
    }


def _split_delta(table, components):
    """将 IoU 变化精确分为三种命中增减和三种误报增减，按两种替换顺序等权。"""
    _, np = geometry._libraries()
    totals = table.sum(0, dtype=np.float64)
    tp, union = totals[..., 0], totals[..., 1]
    hit_factor = (1 / union[0] + 1 / union[1]) / 2
    fp_factor = (tp[0] + tp[1]) / (2 * union[0] * union[1])
    effects = {}
    other = tp[1] - tp[0]
    for size in ("short", "long"):
        part = components[f"large_oblique_side_{size}"]
        before, after = (np.asarray(part[k]["false_negative_pixels"]["by_seed"]) for k in SIDES)
        hits = before - after
        effects[f"{size}_tp"] = hits * hit_factor
        other -= hits
    effects["other_tp"] = other * hit_factor
    for i, name in enumerate(("background_fp", "net_fp", "occlusion_fp"), start=3):
        effects[name] = (totals[0, :, i] - totals[1, :, i]) * fp_factor
    expected = tp[1] / union[1] - tp[0] / union[0]
    if not np.allclose(sum(effects.values()), expected, rtol=0, atol=1e-12):
        raise ConfigError("逐种子像素变化分解与原图 IoU 差异不符")
    return {key: _average(values) for key, values in effects.items()}


def threshold_deltas(reports):
    """输入已逐份核验且按同种子排齐的两组三份报告。仅在同类得分和相同网格下比较。"""
    _, np = geometry._libraries()
    if len(reports) != 6 or any(r.get("part") != "val" for r in reports):
        raise ConfigError("需要六份验证阈值曲线")
    first = reports[0]
    grid = first["thresholds"]
    predictor = first.get("predictor")
    if not predictor or any(
        report["thresholds"] != grid
        or report.get("predictor") != predictor
        or report["operator"] != first["operator"]
        for report in reports
    ):
        return None
    scores, selected = [], []
    for report in reports:
        sweep = report["sweep"]
        if [r["threshold"] for r in sweep] != grid or report["threshold"] not in grid:
            raise ConfigError("候选阈值扫描与验证网格不符")
        scores.append([r["global_iou"] for r in sweep])
        selected.append(grid.index(report["threshold"]))
    baseline, candidate = np.asarray(scores, dtype=np.float64).reshape(2, 3, len(grid))
    seeds = np.arange(3)
    original = baseline[seeds, selected[:3]]
    reused = candidate[seeds, selected[:3]]
    calibrated = candidate[seeds, selected[3:]]
    return {
        "predictor": predictor,
        "same_threshold": [
            {"threshold": t, "delta": _average(candidate[:, i] - baseline[:, i])}
            for i, t in enumerate(grid)
        ],
        "reuse_baseline": _average(reused - original),
        "recalibration": _average(calibrated - reused),
    }


CELLS = ("baseline", "factor_a", "factor_b", "both")


def _effects(scores):
    """四格中三种子的全局 IoU。用差值之差计算交互，避免把两个均值收益直接相加。"""
    base, a, b, both = scores
    return {
        "scores": {k: _average(v) for k, v in zip(CELLS, scores, strict=True)},
        "a_without_b": _average(a - base),
        "a_with_b": _average(both - b),
        "b_without_a": _average(b - base),
        "b_with_a": _average(both - a),
        "combined_change": _average(both - base),
        "interaction": _average((both - b) - (a - base)),
    }


def _factor_scene(table, draws, seed):
    """每次抽到的帧索引在四格和三个种子间同步，先求交并总和，再做比值和配对差。"""
    _, np = geometry._libraries()
    n = len(table)
    if not n:
        return None
    hit, union = table[..., 0], table[..., 1]
    result = _effects(hit.sum(0) / union.sum(0))
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for start in range(0, draws, 1024):
        size = min(draws - start, 1024)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        scores = (weights @ hit.reshape(n, 12)) / (weights @ union.reshape(n, 12))
        base, a, b, both = scores.reshape(size, 4, 3).transpose(1, 0, 2)
        values[start : start + size] = ((both - b) - (a - base)).mean(axis=1)
    return {
        **result,
        "frames": n,
        "interaction_percentile95": np.quantile(values, [0.025, 0.975], method="linear").tolist(),
    }


def factorial(first, second, reports, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """两个已核对的 BoardPairs 依次表示未开启 B 和开启 B 时的 A 对照。只用稠密概率。"""
    _, np = geometry._libraries()
    if type(draws) is not int or draws < 1 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ConfigError("重采样次数或随机种子无效")
    if (
        not first.names
        or first.names != second.names
        or first.nets != second.nets
        or first.seeds != second.seeds
    ):
        raise ConfigError("两对实验的帧、场景与种子须一致且非空")
    if len(reports) != 12 or any(
        r.get("part") != "val"
        or r.get("predictor") not in ("board-union", "board-context")
        or r.get("operator") != ">="
        or r.get("params", {}).get("hflip")
        for r in reports
    ):
        raise ConfigError("双因素只接受十二份未镜像的稠密验证记录")
    grid = reports[0]["thresholds"]
    if not grid or any(
        r["thresholds"] != grid
        or r["threshold"] not in grid
        or [v["threshold"] for v in r["sweep"]] != grid
        for r in reports
    ):
        raise ConfigError("四组的阈值网格须一致")
    table = np.concatenate((np.stack(first.tables), np.stack(second.tables)), axis=1)
    targets = table[..., 0] + table[..., 2]
    if not np.all(targets == targets[:, :1, :1]):
        raise ConfigError("四组的逐帧前景像素不一致")
    net = np.asarray(first.nets, dtype=bool)
    scenes = {
        k: _factor_scene(table[take], draws, seed)
        for k, take in (("all", np.ones_like(net)), ("net", net), ("no_net", ~net))
    }
    by_seed = [r["threshold"] for r in reports[:3]]
    fixed = np.array(
        [r["sweep"][grid.index(by_seed[i % 3])]["global_iou"] for i, r in enumerate(reports)]
    ).reshape(4, 3)
    selected = np.array([r["global_iou"] for r in reports]).reshape(4, 3)
    actual = table[..., 0].sum(0) / table[..., 1].sum(0)
    if not np.array_equal(selected, actual) or not np.array_equal(fixed[0], actual[0]):
        raise ConfigError("阈值扫描和入选掩膜不一致")
    return {
        "schema": "soccernet-board-factorial-v1",
        "seeds": list(first.seeds),
        "formula": "(both - factor_b) - (factor_a - baseline)",
        "scenes": scenes,
        "reuse_baseline": {"thresholds": by_seed, **_effects(fixed)},
        "resampling": {
            "draws": draws,
            "seed": seed,
            "unit": "frame",
            "shared_indices": True,
            "scope": "三个种子和四组共用帧索引。固定各自校准，不代表跨比赛区间。",
        },
    }


class BoardPairs:
    """每帧只解析一次真值连通域。先输入三份基线，再按相同种子顺序输入三份候选。"""

    def __init__(self, seeds):
        if (
            not isinstance(seeds, (list, tuple))
            or len(seeds) != 3
            or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != 3
        ):
            raise ConfigError("须提供三个不同的非负整数训练种子")
        self.seeds = list(seeds)
        self.names = []
        self.nets = []
        self.tables = []
        self.flips = []
        self.regions = []
        self.hits = []

    def add(self, image, labels, masks):
        """返回可核对归档的六行统计。当前官方验证帧均含可见栏面。"""
        _, np = geometry._libraries()
        geometry._check_labels(labels)
        if not isinstance(image, str) or not image or image in self.names:
            raise ConfigError("帧名为空或重复")
        if (
            not isinstance(masks, (list, tuple))
            or len(masks) != 6
            or any(
                not isinstance(p, np.ndarray) or p.dtype != np.bool_ or p.shape != labels.shape
                for p in masks
            )
        ):
            raise ConfigError("需要两组各三份与标签同尺寸的布尔掩膜")
        board = (labels == 1).astype(np.uint8)
        size = int(board.sum())
        if not size:
            raise ConfigError("本诊断只接受含有可见栏面的验证帧")
        net = bool((labels == 2).any())
        scene = "board" + ("+net" if net else "") + ("+occlusion" if (labels == 3).any() else "")
        ids, stats, area, angle, elong = geometry._regions(board)
        n = len(area)
        side = (stats[:, 0] == 0) | (stats[:, 0] + stats[:, 2] == labels.shape[1])
        self.regions.append(
            np.column_stack(
                (
                    np.full(n, len(self.names)),
                    np.arange(1, n + 1),
                    stats,
                    angle,
                    elong,
                    np.full(n, net),
                    side,
                    np.full(n, labels.shape[1]),
                )
            )
        )
        self.names.append(image)
        self.nets.append(net)
        rows, counts, hits = [], [], []
        for p in masks:
            bg, tp, goal, occ = map(int, np.bincount(labels[p], minlength=4))
            fp = bg + goal + occ
            union = size + fp
            counts.append((tp, union, size - tp, bg, goal, occ))
            hits.append(np.bincount(ids[p], minlength=n + 1)[1:])
            rows.append(
                {
                    "image": image,
                    "scene": scene,
                    "target_pixels": size,
                    "predicted_pixels": tp + fp,
                    "intersection": tp,
                    "union": union,
                    "iou": tp / union,
                }
            )
        self.tables.append(np.asarray(counts, dtype=np.int64).reshape(2, 3, 6))
        self.hits.append(np.stack(hits, axis=1).reshape(n, 2, 3))
        changes = []
        for j in range(3):
            # 共同预测为前景的像素不发生变化，按真实类别拆出其余四种变化。
            shared = labels[masks[j] & masks[j + 3]]
            common_tp = int((shared == 1).sum())
            common_fp = len(shared) - common_tp
            ref, alt = rows[j], rows[j + 3]
            changes.append(
                (
                    alt["intersection"] - common_tp,
                    ref["intersection"] - common_tp,
                    ref["union"] - size - common_fp,
                    alt["union"] - size - common_fp,
                )
            )
        self.flips.append(changes)
        return rows

    def report(self, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
        _, np = geometry._libraries()
        if not self.names:
            raise ConfigError("缺少配对验证帧")
        if type(draws) is not int or draws < 1 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ConfigError("重采样次数须为正整数，随机种子须为无符号 32 位整数")
        table = np.stack(self.tables)
        changes = np.asarray(self.flips, dtype=np.int64)
        net = np.array(self.nets)
        subsets = {"all": np.ones_like(net), "net": net, "no_net": ~net}
        iou = table[..., 0] / table[..., 1]
        frames = [
            {
                "image": name,
                "net_frame": bool(net[i]),
                "target_pixels": int(table[i, 0, 0, 0] + table[i, 0, 0, 2]),
                "baseline_iou": iou[i, 0].tolist(),
                "candidate_iou": iou[i, 1].tolist(),
                "baseline_net_fp": table[i, 0, :, 4].tolist(),
                "candidate_net_fp": table[i, 1, :, 4].tolist(),
                "mean_iou_delta": float((iou[i, 1] - iou[i, 0]).mean()),
                "pixel_changes": {
                    key: count.tolist() for key, count in zip(CHANGES, changes[i].T, strict=True)
                },
            }
            for i, name in enumerate(self.names)
        ]
        segments = _segments(np.concatenate(self.regions), np.concatenate(self.hits), self.names)
        return {
            "schema": SCHEMA,
            "seeds": list(self.seeds),
            "frames": frames,
            "resampling": {
                "draws": draws,
                "seed": seed,
                "unit": "frame",
                "shared_indices": True,
                "statistic": "mean_over_seeds(candidate_global_iou - baseline_global_iou)",
                "percentiles": [2.5, 97.5],
                "scope": "各组内整帧有放回配对重采样。验证阈值固定。缺少比赛编号，描述性区间不能作为跨比赛置信区间。",
            },
            "scenes": {
                k: _scene(table[take], changes[take], draws, seed) for k, take in subsets.items()
            },
            **segments,
            "iou_decomposition": _split_delta(table, segments["components"]),
        }

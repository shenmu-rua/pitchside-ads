"""按原图区域分解可见栏面漏检和误检，并模拟现行全帧仿射的角度覆盖。只处理标签和二值掩膜。"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.board_errors import ISOLATED_MIN

if TYPE_CHECKING:
    import numpy as np

SCHEMA = "soccernet-board-geometry-v1"
MIN_AREA = 2048
MIN_LARGE = 8192
RADIUS = 16
DEGREES = (4, 6, 8)


def _libraries():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ConfigError("几何诊断需要 NumPy 和 OpenCV，请安装 infer 依赖组") from exc
    return cv2, np


def _check_labels(labels):
    _, np = _libraries()
    if (
        not isinstance(labels, np.ndarray)
        or labels.ndim != 2
        or not labels.size
        or labels.dtype != np.uint8
        or labels.max() > 3
    ):
        raise ConfigError("需要二维非空 uint8 索引掩膜，索引范围为 0–3")


def _regions(board):
    """八连通域统计。像素视为单位正方形，二阶中心矩的对角线各加 1/12。"""
    cv2, np = _libraries()
    n, ids, stats, _ = cv2.connectedComponentsWithStats(board, connectivity=8)
    area = stats[1:, cv2.CC_STAT_AREA]
    y, x = np.nonzero(board)
    key = ids[y, x]
    x = (x - stats[key, cv2.CC_STAT_LEFT]).astype(np.float64)
    y = (y - stats[key, cv2.CC_STAT_TOP]).astype(np.float64)

    def summed(values):
        return np.bincount(key, weights=values, minlength=n)[1:]

    # 将协方差整体乘以面积的平方，避免在恰为 4:1 的长方形上因除法舍入误判。
    sx, sy = summed(x), summed(y)
    xx = area * summed(x * x) - sx * sx
    yy = area * summed(y * y) - sy * sy
    xy = area * summed(x * y) - sx * sy
    angle = np.abs(np.rad2deg(0.5 * np.arctan2(2 * xy, xx - yy)))
    spread = 6 * np.hypot(xx - yy, 2 * xy)
    trace = 6 * (xx + yy) + area.astype(np.float64) ** 2
    # 主、次轴均方根之比至少 4。等价于较大的特征值至少是较小特征值的 16 倍。
    elongated = 17 * spread >= 15 * trace
    return ids, stats[1:], area, angle, elongated


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _segment(counts):
    if "intersection" not in counts:
        return dict(counts)
    hit = counts["intersection"]
    union = counts["target_pixels"] + counts["false_positive_pixels"]
    return {
        **counts,
        "global_iou": _ratio(hit, union),
        "pixel_recall": _ratio(hit, counts["target_pixels"]),
    }


class LabelRoundTrip:
    """只量化二值真值网格缩放与还原的差异。所有数字均与模型输出无关。"""

    def __init__(self, sizes=(960, 1536, 1920)):
        if (
            not sizes
            or any(type(s) is not int or s <= 0 for s in sizes)
            or len(set(sizes)) != len(sizes)
        ):
            raise ConfigError("重采样长边须为互不相同的正整数")
        self.counts = {size: {t: Counter() for t in (0.35, 0.5, 0.65)} for size in sizes}
        self.images = 0

    def add(self, labels: np.ndarray) -> None:
        _check_labels(labels)
        cv2, np = _libraries()
        h, w = labels.shape
        board = labels == 1
        binary = board.astype(np.uint8)
        area = int(np.count_nonzero(board))
        for size, buckets in self.counts.items():
            scale = size / max(w, h)
            shape = max(1, round(w * scale)), max(1, round(h * scale))
            small = cv2.resize(binary, shape, interpolation=cv2.INTER_NEAREST_EXACT)
            restored = cv2.resize(small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            for threshold, counts in buckets.items():
                mask = restored >= threshold
                kept = int(np.count_nonzero(board & mask))
                counts.update(
                    original_pixels=area,
                    intersection=kept,
                    removed_pixels=area - kept,
                    added_pixels=int(np.count_nonzero(mask)) - kept,
                )
        self.images += 1

    def report(self) -> dict:
        if not self.images:
            raise ConfigError("没有可供重采样的训练标签")
        return {
            "images": self.images,
            "grids": {
                str(size): [
                    {
                        "threshold": threshold,
                        **counts,
                        "roundtrip_iou": _ratio(
                            counts["intersection"],
                            counts["original_pixels"] + counts["added_pixels"],
                        ),
                    }
                    for threshold, counts in buckets.items()
                ]
                for size, buckets in self.counts.items()
            },
        }


class BoardGeometry:
    """逐帧累加标量。训练分区仅给出真值统计，不生成预测指标。"""

    def __init__(self, *, predictions: bool):
        self.predictions = predictions
        self.scenes = {"net": Counter(), "no_net": Counter(), "all": Counter()}
        self.components: dict[str, Counter] = {}
        self.near = Counter()
        self.errors = Counter()
        self.labels = Counter()

    def add(self, labels: np.ndarray, prediction: np.ndarray | None = None):
        _check_labels(labels)
        cv2, np = _libraries()
        if self.predictions:
            if (
                not isinstance(prediction, np.ndarray)
                or prediction.shape != labels.shape
                or prediction.dtype != np.bool_
            ):
                raise ConfigError("预测须为与真值同尺寸的布尔掩膜")
        elif prediction is not None:
            raise ConfigError("训练标签统计不接受预测")
        pixels = np.bincount(labels.ravel(), minlength=4)
        self.labels.update(
            dict(zip(("background", "board", "net", "occlusion"), map(int, pixels), strict=True))
        )
        net = bool(pixels[2])
        board = (labels == 1).astype(np.uint8)
        kernel = np.ones((RADIUS * 2 + 1, RADIUS * 2 + 1), np.uint8)
        near = cv2.dilate((labels == 2).astype(np.uint8), kernel).astype(bool)
        frame = {"images": 1, "target_pixels": int(pixels[1])}
        self.near["target_pixels"] += int(board[near].sum())
        ids, stats, area, angle, elongated = _regions(board)
        if prediction is not None:
            hit = np.bincount(ids[prediction], minlength=len(area) + 1)[1:]
            fn = (board == 1) & ~prediction
            fp = (board == 0) & prediction
            frame.update(
                intersection=int(hit.sum()),
                false_positive_pixels=int(fp.sum()),
                false_negative_pixels=int(fn.sum()),
            )
            self.near.update(
                intersection=int((prediction & near & ~fp).sum()),
                false_positive_pixels=int(fp[near].sum()),
                false_negative_pixels=int(fn[near].sum()),
            )
            self._false_positives(labels, board, prediction, fp)
        self.scenes["all"].update(frame)
        self.scenes["net" if net else "no_net"].update(frame)
        width, height = stats[:, 2], stats[:, 3]
        hard = (area >= MIN_AREA) & (width < 4 * height)
        groups = {
            "all": area > 0,
            "small": area < 512,
            "large": area >= MIN_LARGE,
            "long": width >= 8 * height,
            "hard": hard,
            "hard_net": hard & net,
            "hard_no_net": hard & (not net),
            "oblique": (area >= MIN_AREA) & elongated & (angle >= 8),
        }
        for name, chosen in groups.items():
            counts = self.components.setdefault(name, Counter())
            total = int(area[chosen].sum())
            counts.update(
                images=int(chosen.any()), components=int(chosen.sum()), target_pixels=total
            )
            if prediction is not None:
                missed = chosen & (hit == 0)
                overlap = int(hit[chosen].sum())
                counts.update(
                    intersection=overlap,
                    false_negative_pixels=total - overlap,
                    missed_components=int(missed.sum()),
                    missed_pixels=int(area[missed].sum()),
                )

    def _false_positives(self, labels, board, prediction, fp):
        cv2, np = _libraries()
        bg, _, net, occ = map(int, np.bincount(labels[fp], minlength=4))
        n, ids, stats, _ = cv2.connectedComponentsWithStats(
            prediction.astype(np.uint8), connectivity=8
        )
        hit = np.bincount(ids[board != 0], minlength=n)
        isolated = (stats[:, cv2.CC_STAT_AREA] >= ISOLATED_MIN) & (hit == 0)
        isolated[0] = False
        rows = np.flatnonzero(board.any(axis=1))
        outside = isolated[ids]
        if rows.size:
            outside[max(0, rows[0] - RADIUS) : rows[-1] + RADIUS + 1] = False
        self.errors.update(
            background=bg,
            net=net,
            occlusion=occ,
            isolated_components=int(isolated.sum()),
            isolated_pixels=int(stats[isolated, cv2.CC_STAT_AREA].sum()),
            isolated_outside_band=int(outside.sum()),
        )

    def report(self) -> dict:
        total = self.scenes["all"]
        if not total["images"]:
            raise ConfigError("缺少可分析的标签")
        groups = {}
        for key, counts in self.components.items():
            size = counts["target_pixels"]
            row = {**counts, "target_share": _ratio(size, total["target_pixels"])}
            if self.predictions:
                row.update(
                    pixel_recall=_ratio(counts["intersection"], size),
                    fn_share=_ratio(
                        counts["false_negative_pixels"], total["false_negative_pixels"]
                    ),
                )
            groups[key] = row
        return {
            "labels": dict(self.labels),
            "scenes": {k: _segment(v) if v else None for k, v in self.scenes.items()},
            "components": groups,
            "near_net": _segment(self.near),
            "false_positives": dict(self.errors) if self.predictions else None,
        }


def _angle_counts(mask, minimum):
    _, _, area, angle, elongated = _regions(mask)
    use = elongated & (area >= minimum)
    return {
        "views": 1,
        "target_pixels": int(area.sum()),
        "under_4": int(area[use & (angle < 4)].sum()),
        "from_8": int(area[use & (angle >= 8)].sum()),
        "from_10_to_13": int(area[use & (angle >= 10) & (angle < 13)].sum()),
        "from_13": int(area[use & (angle >= 13)].sum()),
    }


class RotationStudy:
    """只对训练标签模拟角度。验证标签以 trials=0 记录缩放后分布，不作增强。"""

    def __init__(self, *, imgsz: int, trials: int = 0, seed: int = 2026):
        if type(imgsz) is not int or imgsz < 1:
            raise ConfigError("长边须为正整数")
        if type(trials) is not int or trials < 0 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ConfigError("模拟次数须为非负整数，种子须为 32 位无符号整数")
        _, np = _libraries()
        self.imgsz, self.trials, self.seed = imgsz, trials, seed
        self.rng = np.random.default_rng(seed)
        self.minimum = MIN_AREA * (imgsz / 1920) ** 2
        self.base = Counter()
        self.augmented = {d: Counter() for d in DEGREES}
        self.expected = 0.0

    def add(self, labels: np.ndarray):
        _check_labels(labels)
        cv2, np = _libraries()
        h, w = labels.shape
        scale = self.imgsz / max(h, w)
        size = max(1, round(w * scale)), max(1, round(h * scale))
        mask = cv2.resize(
            (labels == 1).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT
        )
        dh, dw = (-size[1]) % 32, (-size[0]) % 32
        mask = cv2.copyMakeBorder(
            mask, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_CONSTANT, value=0
        )
        base = _angle_counts(mask, self.minimum)
        self.base.update(base)
        h, w = mask.shape
        # 复用相同的随机几何参数。左右翻转不改变绝对倾角与面积。
        for r, z, x, y in self.rng.uniform(-1, 1, (self.trials, 4)):
            zoom = 1 + 0.2 * z
            self.expected += base["target_pixels"] * float(zoom**2)
            for degrees in DEGREES:
                matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), degrees * r, zoom)
                matrix[:, 2] += np.array([0.08 * w * x, 0.08 * h * y])
                moved = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
                self.augmented[degrees].update(_angle_counts(moved, self.minimum))

    def report(self) -> dict:
        def ratios(counts):
            return {
                k: _ratio(v, counts["target_pixels"]) if k not in ("target_pixels", "views") else v
                for k, v in counts.items()
            }

        if not self.base:
            raise ConfigError("缺少可分析的标签")
        return {
            "imgsz": self.imgsz,
            "minimum_pixels": self.minimum,
            "seed": self.seed,
            "trials_per_image": self.trials,
            "original": ratios(self.base),
            "rotations": {
                str(d): {**ratios(c), "retention": _ratio(c["target_pixels"], self.expected)}
                for d, c in self.augmented.items()
                if c
            },
        }

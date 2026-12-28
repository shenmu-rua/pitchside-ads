"""可见栏面分割的原图误差分解。只消费核验器提供的布尔掩膜，不加载模型。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError

if TYPE_CHECKING:
    import numpy as np

SCHEMA = "soccernet-board-errors-v1"
MISSED_MIN = 512
ISOLATED_MIN = 512
BOUNDARY_PX = 10


def error_counts(truth: np.ndarray, prediction: np.ndarray) -> dict[str, int]:
    """先分离零交集的大连通域，再对剩余 FP/FN 计算到真值异类像素的欧氏距离。"""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ConfigError("原图误差分析需要 NumPy 和 OpenCV，请安装 infer 依赖组") from exc
    if (
        not all(isinstance(m, np.ndarray) and m.dtype == np.bool_ for m in (truth, prediction))
        or truth.ndim != 2
        or truth.shape != prediction.shape
        or not truth.size
    ):
        raise ConfigError("须提供同尺寸的非空二维布尔掩膜")
    overlap = truth & prediction

    def unmatched(mask, minimum):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        hit = np.bincount(labels[overlap], minlength=n)
        chosen = (stats[:, cv2.CC_STAT_AREA] >= minimum) & (hit == 0)
        chosen[0] = False
        return int(chosen.sum()), chosen[labels]

    def near(side, remaining):
        if not remaining.any() or side.all():  # 图内没有异类像素时，图像外沿不算真值边缘
            return 0
        d = cv2.distanceTransform(side.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return int(np.count_nonzero(d[remaining] <= BOUNDARY_PX))

    fn = truth & ~prediction
    fp = prediction & ~truth
    missed_n, missed = unmatched(truth, MISSED_MIN)
    isolated_n, isolated = unmatched(prediction, ISOLATED_MIN)
    inner = near(truth, fn & ~missed)
    outer = near(~truth, fp & ~isolated)
    n_fn, n_fp = int(fn.sum()), int(fp.sum())
    n_missed, n_isolated = int(missed.sum()), int(isolated.sum())
    return {
        "false_negative_pixels": n_fn,
        "false_positive_pixels": n_fp,
        "error_pixels": n_fn + n_fp,
        "missed_components": missed_n,
        "isolated_components": isolated_n,
        "missed_pixels": n_missed,
        "isolated_pixels": n_isolated,
        "boundary_pixels": inner + outer,
        "other_pixels": n_fn + n_fp - n_missed - n_isolated - inner - outer,
        "boundary_fn": inner,
        "boundary_fp": outer,
    }


class BoardErrors:
    """作为 verify 的逐帧回调使用。只缓存标量，核验失败时不输出部分结果。"""

    def __init__(self) -> None:
        self.frames: list[dict] = []

    def add(self, row: dict, truth: np.ndarray, prediction: np.ndarray) -> None:
        counts = error_counts(truth, prediction)
        if (
            counts["false_negative_pixels"] != row["target_pixels"] - row["intersection"]
            or counts["false_positive_pixels"] != row["predicted_pixels"] - row["intersection"]
        ):
            raise ConfigError(f"{row['image']} 的误差像素与逐帧记录不符")
        self.frames.append({**row, **counts})

    def report(self, archive: dict) -> dict:
        """保留验证来源、掩膜指纹、阈值与逐帧路径，便于核对本次分解的范围。"""
        if not self.frames or not archive.get("ok"):
            raise ConfigError("需要已核验的非空掩膜归档")

        def summed(frames):
            fields = self.frames[0].keys() - {"image", "scene", "iou"}
            return {"images": len(frames), **{k: sum(r[k] for r in frames) for k in sorted(fields)}}

        totals = summed(self.frames)
        for key in (
            "images",
            "intersection",
            "union",
            "false_negative_pixels",
            "false_positive_pixels",
        ):
            if totals[key] != archive[key]:
                raise ConfigError(f"误差汇总与归档的 {key} 不符")
        return {
            "schema": SCHEMA,
            "archive": archive,
            "criteria": {
                "connectivity": 8,
                "missed_min_pixels": MISSED_MIN,
                "isolated_min_pixels": ISOLATED_MIN,
                "boundary_max_distance_px": BOUNDARY_PX,
            },
            "total": totals,
            "by_scene": {
                scene: summed([r for r in self.frames if r["scene"] == scene])
                for scene in sorted({r["scene"] for r in self.frames})
            },
            "frames": self.frames,
        }

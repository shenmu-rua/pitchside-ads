"""训练时仅对长条拼接的三张附图做完整标志子窗裁剪。"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np
from ultralytics.utils.instance import Instances

from pitchside_ads.train.logo_strip import LogoStripTrainer, StripTransform

GUARD_PX = 2
PROBABILITY = 0.5


def _splits(inst: Instances, original: tuple, resized: tuple) -> list:
    """在实际像素网格找垂直切线。两侧都有完整标志，且放大倍率不超过三倍。"""
    h, w = resized
    if len(inst) < 2 or h >= w:
        return []
    points = inst.segments * np.array([w, h], dtype=np.float32)
    # 原四角点和重拟合矩形都必须与切线相隔至少两个原生像素。
    fitted = np.array([cv2.boxPoints(cv2.minAreaRect(s)) for s in points])
    x_min = np.minimum(points[:, :, 0].min(1), fitted[:, :, 0].min(1))
    x_max = np.maximum(points[:, :, 0].max(1), fitted[:, :, 0].max(1))
    guard = GUARD_PX * w / original[1]
    limit = max(math.ceil(w / 3), h)
    order = np.argsort(x_min)
    choices = []
    for k in range(1, len(order)):
        left, right = order[:k], order[k:]
        lo, hi = float(x_max[left].max()), float(x_min[right].min())
        start = max(math.ceil(lo + guard), limit)
        end = min(math.floor(hi - guard), w - limit)
        if start <= end:
            x = (start + end) // 2
            margin = min(x - lo, hi - x) * original[1] / w
            choices.append((x, np.sort(left), np.sort(right), margin))
    return choices


class DonorWindow:
    """挂到 Mosaic.pre_transform，抽样仅读取独立随机数流，不改动原图缓存或主图。"""

    def __init__(self, seed: int):
        self.seed = seed
        self.rng = random.Random(f"logo-window:{seed}")
        self.seen = self.eligible = self.applied = self.left = 0
        self.input_boxes = self.kept_boxes = self.excluded_boxes = 0
        self.min_guard = self.min_zoom = math.inf
        self.max_zoom = 0.0

    def __call__(self, labels: dict) -> dict:
        inst = labels["instances"]
        image = labels["img"]
        h, w = image.shape[:2]
        if (
            not inst.normalized
            or inst.keypoints is not None
            or len(inst.segments) != len(inst)
            or len(labels["cls"]) != len(inst)
            or labels["resized_shape"] != (h, w)
        ):
            raise ValueError("子窗需要归一化且图框对应的 OBB 附图")
        self.seen += 1
        self.input_boxes += len(inst)
        self.kept_boxes += len(inst)
        choices = _splits(inst, labels["ori_shape"], (h, w))
        if not choices:
            return labels
        self.eligible += 1
        if self.rng.random() >= PROBABILITY:
            return labels

        x, left, right, margin = self.rng.choice(choices)
        a, b, keep = self.rng.choice(((0, x, left), (x, w, right)))
        zoom = w / (b - a)
        cropped = cv2.resize(image[:, a:b], (w, round(h * zoom)), interpolation=cv2.INTER_LINEAR)
        segments = inst.segments[keep].copy()
        segments[:, :, 0] = (segments[:, :, 0] * w - a) / (b - a)
        boxes = np.concatenate((segments.min(1), segments.max(1)), axis=1)
        if not np.isfinite(boxes).all() or boxes.min() < -1e-5 or boxes.max() > 1.00001:
            raise ValueError("子窗裁剪后标志越界")
        self.applied += 1
        self.left += int(a == 0)
        self.min_guard = min(self.min_guard, margin)
        self.min_zoom = min(self.min_zoom, zoom)
        self.max_zoom = max(self.max_zoom, zoom)
        self.excluded_boxes += len(inst) - len(keep)
        self.kept_boxes -= len(inst) - len(keep)
        # _stack 只取主图的元数据。裁过的附图不能继续宣称原有的逆映射。
        out = {**labels, "img": cropped, "resized_shape": cropped.shape[:2]}
        out.pop("ratio_pad", None)
        out["cls"] = labels["cls"][keep].copy()
        out["instances"] = Instances(boxes, segments, bbox_format="xyxy", normalized=True)
        return out

    def evidence(self) -> dict:
        if not self.applied or self.kept_boxes + self.excluded_boxes != self.input_boxes:
            raise ValueError("子窗没有生效或附图标志数不守恒")
        return {
            "seed": self.seed,
            "probability": PROBABILITY,
            "guard_px": GUARD_PX,
            "seen": self.seen,
            "eligible": self.eligible,
            "applied": self.applied,
            "left": self.left,
            "right": self.applied - self.left,
            "input_boxes": self.input_boxes,
            "kept_boxes": self.kept_boxes,
            "excluded_boxes": self.excluded_boxes,
            "min_guard_px": self.min_guard,
            "min_zoom": self.min_zoom,
            "max_zoom": self.max_zoom,
            "applied_per_eligible": self.applied / self.eligible,
            "applied_per_donor": self.applied / self.seen,
        }


class LogoWindowTrainer(LogoStripTrainer):
    """复用原始两段训练。关闭拼接时框架重建增强，第二段不安装子窗。"""

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode != "train":
            return ds
        stage = ds.transforms[0]
        if (
            not isinstance(stage, StripTransform)
            or stage.mosaic.p != 1.0
            or stage.mosaic.n != 4
            or stage.mosaic.pre_transform is not None
            or self.args.workers
            or self.world_size > 1
            or self.args.compile
            or self.args.resume
            or self.args.time
            or not 0 < self.args.close_mosaic < self.args.epochs
        ):
            raise ValueError("子窗需要单设备、零工作进程、先四图拼接后单图的完整训练")
        self.window = DonorWindow(self.args.seed)
        stage.mosaic.pre_transform = self.window
        self.closed_at = None
        self.train_boxes = sum(len(item["cls"]) for item in ds.labels)
        return ds

    def _close_dataloader_mosaic(self):
        self.closed_at = self.window.seen
        super()._close_dataloader_mosaic()
        mosaic = self.strip_history[-1].mosaic
        if mosaic.p != 0 or mosaic.pre_transform is not None:
            raise ValueError("关闭长条拼接后仍存在附图子窗")

    def window_evidence(self) -> dict:
        data = self.window.evidence()
        close = self.args.close_mosaic
        if len(self.strip_history) != 2 or self.closed_at != data["seen"]:
            raise ValueError("单图阶段仍执行了附图裁剪或训练不完整")
        first, last = self.strip_history
        if (
            self.closed_at != first.stacked * 3
            or first.boxes != self.train_boxes * (self.args.epochs - close) + data["kept_boxes"]
            or last.stacked
            or last.boxes != self.train_boxes * close
        ):
            raise ValueError("子窗附图数与两阶段标志数不匹配")
        return {
            **data,
            "train_boxes": self.train_boxes,
            "single_donors": data["seen"] - self.closed_at,
        }

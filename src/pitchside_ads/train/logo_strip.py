"""只在启用栏内标志增强时导入，适配 Ultralytics 8.4.255 的 OBB 训练流水线。"""

from __future__ import annotations

import random

import cv2
import numpy as np
from ultralytics.data.augment import Mosaic, RandomPerspective
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils.instance import Instances


def _stack(patches: list[dict], gap: int = 16) -> dict:
    """沿纵向拼接长条，保留各自像素尺度。修改的只有本次取出的样本副本。"""
    images = [p["img"] for p in patches]
    width = max(im.shape[1] for im in images)
    height = sum(im.shape[0] for im in images) + gap * (len(images) - 1)
    canvas = np.full((height, width, images[0].shape[2]), 114, dtype=images[0].dtype)
    y = 0
    for part, image in zip(patches, images, strict=True):
        h, w = image.shape[:2]
        x = (width - w) // 2
        canvas[y : y + h, x : x + w] = image
        inst = part["instances"]
        inst.convert_bbox("xyxy")
        inst.denormalize(w, h)
        inst.add_padding(x, y)
        y += h + gap
    return {
        **patches[0],
        "img": canvas,
        "resized_shape": canvas.shape[:2],
        "cls": np.concatenate([p["cls"] for p in patches]),
        "instances": Instances.concatenate([p["instances"] for p in patches]),
    }


def _fit(params: dict, instances: Instances, margin: int = 8) -> None:
    """仅在必要时等比缩小，再做满足四角点边界约束的最小平移。"""
    if not len(instances):
        return
    segments = instances.segments
    if instances.normalized:
        segments = segments * np.asarray(params["orig_shape"][::-1], dtype=np.float32)
    # Format 会对每个轮廓重新拟合最小面积矩形。四角略偏离矩形时，先包住拟合结果。
    points = np.concatenate([cv2.boxPoints(cv2.minAreaRect(s)) for s in segments])
    size = np.asarray(params["size"], dtype=np.float32)
    # 旋转后重新拟合时，近似矩形的最优边可能切换。另留 1/8 像素抵消重拟合偏差。
    bound = margin + 0.125
    if margin < 0 or np.min(size) <= 2 * bound:
        raise ValueError("四角边距超出图像尺寸")
    matrix = params["M"]
    projected = points @ matrix[:2, :2].T + matrix[:2, 2]
    span = np.ptp(projected, axis=0)
    factor = min(1.0, float(np.min((size - 2 * bound) / np.maximum(span, 1e-6))))
    matrix[:2, :2] *= factor
    matrix[:2, 2] = (matrix[:2, 2] - size / 2) * factor + size / 2
    params["scale"] *= factor
    projected = points @ matrix[:2, :2].T + matrix[:2, 2]
    matrix[:2, 2] += np.clip(0.0, bound - projected.min(0), size - bound - projected.max(0))


class StripTransform:
    """替换训练集原始几何变换，沿用原始采样器、仿射参数、颜色、翻转和 OBB 格式化。"""

    def __init__(self, mosaic: Mosaic, affine: RandomPerspective):
        self.mosaic = mosaic
        self.affine = affine
        self.outputs = self.stacked = self.boxes = self.filtered = 0
        self.min_margin = self.min_side = float("inf")

    def __call__(self, labels: dict) -> dict:
        if random.random() < self.mosaic.p:
            # 复用原采样器获取三张训练图，无需加载或保存任何额外文件。
            self.mosaic.get_params(labels)
            labels = _stack([labels, *labels.pop("mix_labels")])
            self.stacked += 1
        count = len(labels["instances"])
        params = self.affine.get_params(labels)
        _fit(params, labels["instances"])
        labels = self.affine.apply_image(labels, params)
        result = self.affine.apply_instances(labels, params)
        self.outputs += 1
        self.boxes += count
        self.filtered += count - len(result["instances"])
        height, width = result["img"].shape[:2]
        for segment in result["instances"].segments:
            rect = cv2.minAreaRect(segment)
            corners = cv2.boxPoints(rect)
            margin = min(corners.min(), width - corners[:, 0].max(), height - corners[:, 1].max())
            self.min_margin = min(self.min_margin, float(margin))
            self.min_side = min(self.min_side, *rect[1])
        return result


def _install(dataset, args) -> None:
    if not dataset.augment or not dataset.use_obb or dataset.rect:
        raise ValueError("栏内标志增强仅支持非矩形批次的 OBB 训练集")
    if any((args.mixup, args.cutmix, args.copy_paste, args.shear, args.perspective)):
        raise ValueError("栏内标志增强不兼容其他混合、剪切或透视变换")
    pre = dataset.transforms[0]
    if not isinstance(pre[0], Mosaic) or not isinstance(pre[-1], RandomPerspective):
        raise RuntimeError("Ultralytics 几何增强流水线已变更，请核对版本")
    dataset.transforms[0] = StripTransform(pre[0], pre[-1])


class LogoStripTrainer(OBBTrainer):
    """只替换训练数据的几何增强，验证和推理继续使用原始流程。"""

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            _install(ds, self.args)
            self.strip_history = [ds.transforms[0]]
        return ds

    def _close_dataloader_mosaic(self):
        # 上游关闭 Mosaic 时会重建全部增强。保留其 p=0，只恢复单图四角约束。
        super()._close_dataloader_mosaic()
        _install(self.train_loader.dataset, self.args)
        self.strip_history.append(self.train_loader.dataset.transforms[0])

    def strip_evidence(self) -> dict:
        """workers=0 时收集两段训练实际进入几何增强的样本。验证集不计入。"""
        stages = self.strip_history
        counts = {
            key: sum(getattr(t, key) for t in stages)
            for key in ("outputs", "stacked", "boxes", "filtered")
        }
        if not counts["stacked"] or not counts["boxes"] or counts["filtered"]:
            raise ValueError("长条拼接没有生效或出现几何过滤，请核对裁剪范围")
        counts["min_margin"] = min(t.min_margin for t in stages)
        counts["min_side"] = min(t.min_side for t in stages)
        if (
            not np.isfinite([counts["min_margin"], counts["min_side"]]).all()
            or counts["min_margin"] < 8
            or counts["min_side"] < 2
        ):
            raise ValueError("增强后存在边距不足 8 像素或短边不足 2 像素")
        counts["phases"] = [
            {k: getattr(t, k) for k in ("outputs", "stacked", "boxes", "filtered")} for t in stages
        ]
        return {**counts, "margin_px": 8, "gap_px": 16, "stages": len(stages)}

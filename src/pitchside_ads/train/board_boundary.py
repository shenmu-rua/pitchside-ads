"""足球广告栏单类分割的边界加权损失。保留上游的匹配、验证及检查点格式。"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from pitchside_ads.common.errors import ConfigError

if TYPE_CHECKING:
    from pitchside_ads.train.registry import TrainJob


@dataclass(frozen=True)
class BoundarySpec:
    """增强后网络输入像素为单位，span_px 是左右各自的最大搜索距离。"""

    edge_gain: float = 0.0
    gap_gain: float = 0.0
    radius_px: int = 4
    span_px: int = 32

    def __post_init__(self) -> None:
        for key in ("edge_gain", "gap_gain"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ConfigError(f"trainer.params.{key} 须为非负有限数")
        for key in ("radius_px", "span_px"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ConfigError(f"trainer.params.{key} 须为正整数")

    @property
    def enabled(self) -> bool:
        return bool(self.edge_gain or self.gap_gain)

    def grid(self, ratio: int) -> tuple[int, int]:
        """映射到增强后掩膜网格，半径和跨度都至少占一格。"""
        if type(ratio) is not int or ratio < 1:
            raise ConfigError("framework.mask_ratio 须为正整数")
        return max(1, round(self.radius_px / ratio)), max(1, round(self.span_px / ratio))

    def preflight(self, job: TrainJob) -> list[str]:
        """仅约束已启用的实验，不改变其他类别、任务和默认训练器的行为。"""
        if not self.enabled:
            return []
        issues = []
        if job.task != "segment" or tuple(job.classes) != ("board",):
            issues.append("边界加权仅支持单类 board 实例分割（segment）")
        for key in ("compile", "multi_scale", "resume", "end2end"):
            if job.framework.get(key):
                issues.append(f"边界加权暂不支持 framework.{key}，请关闭该项")
        device = job.framework.get("device")
        if (isinstance(device, (tuple, list)) and len(device) > 1) or (
            isinstance(device, str) and "," in device
        ):
            issues.append("边界加权需要单设备，避免多进程丢失训练回调")
        try:
            self.grid(job.framework.get("mask_ratio", 4))
        except ConfigError as error:
            issues.append(str(error))
        return issues


def signals(union, radius: int, span: int, *, include_gap: bool = True):
    """同一行左右都有栏面时，背景像素可能来自横向断裂或遮挡。此图仅是几何代理。"""
    import torch.nn.functional as F

    board = union.float()[None, None]

    def dilate(x):
        return F.max_pool2d(x, 2 * radius + 1, stride=1, padding=radius)

    # max_pool 的缺省边界为负无穷，画幅边缘本身不产生假轮廓。
    edge = dilate(board) + dilate(-board)
    if not include_gap:
        return edge[0, 0], 0.0
    left = F.max_pool2d(F.pad(board, (span, 0, 0, 0)), (1, span + 1), stride=1)
    right = F.max_pool2d(F.pad(board, (0, span, 0, 0)), (1, span + 1), stride=1)
    gap = (1.0 - board) * left * right
    return edge[0, 0], (edge * dilate(gap))[0, 0]


def weight_map(gt, union, emphasis, boxes):
    """在各自真值框内归一化。别的栏面实例在此实例中是负类，不额外放大其负梯度。"""
    import torch
    from ultralytics.utils.ops import crop_mask

    region = crop_mask(torch.ones_like(gt, dtype=torch.float32), boxes)
    count = region.sum((1, 2), keepdim=True)
    own_or_bg = (gt > 0) | ~union
    weights = region * (1.0 + emphasis * own_or_bg)
    return weights * (count / weights.sum((1, 2), keepdim=True).clamp_min(1))


def weighted_instance_loss(
    spec: BoundarySpec,
    ratio: int,
    overlap: bool,
    fg_mask,
    masks,
    target_gt_idx,
    target_bboxes,
    batch_idx,
    proto,
    pred_masks,
    imgsz,
    *,
    max_pixels=1 << 21,
):
    """复用上游分配、原型插值和外层归一。此处的 proto 已和监督网格对齐。"""
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.ops import xyxy2xywh

    h, w = proto.shape[-2:]
    radius, span = spec.grid(ratio)
    b, a = fg_mask.nonzero(as_tuple=True)
    if a.numel() == 0:
        return (proto * 0).sum() + (pred_masks * 0).sum()
    normal = target_bboxes[b, a].float() / imgsz[[1, 0, 1, 0]].float()
    boxes = normal * normal.new_tensor([w, h, w, h])
    area = xyxy2xywh(normal)[:, 2:].prod(-1)
    ids, coeffs = target_gt_idx[b, a], pred_masks[b, a]

    # crop_mask 使用 x1 <= x < x2，整数切片两端都取 ceil。一次批量传回边界，
    # 每图只裁一块原型，避免同一个目标的多个正样本反复对整图做矩阵乘法。
    regions = torch.cat((b[:, None], boxes.ceil().long()), dim=1).tolist()
    total = proto.new_zeros((), dtype=torch.float32)
    start = 0
    while start < len(regions):
        image, x1, y1, x2, y2 = regions[start]
        end = start + 1
        while end < len(regions) and regions[end][0] == image:
            _, lft, top, rgt, bot = regions[end]
            x1, y1, x2, y2 = min(x1, lft), min(y1, top), max(x2, rgt), max(y2, bot)
            end += 1
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x1 >= x2 or y1 >= y2:
            total = total + (proto[image, :, 0, 0] * 0).sum() + (coeffs[start:end] * 0).sum()
            start = end
            continue
        with torch.no_grad():
            # 先扩到足以计算左右缺口与膨胀轮廓的范围，再裁到监督区。保留框外邻居。
            extra = radius + (span if spec.gap_gain else 0)
            left, top = max(0, x1 - extra), max(0, y1 - radius)
            rect = (..., slice(top, y2 + radius), slice(left, x2 + extra))
            crop = (..., slice(y1 - top, y2 - top), slice(x1 - left, x2 - left))
            labels = masks[image][rect] if overlap else masks[rect][batch_idx.flatten() == image]
            visible = labels > 0 if overlap else (labels > 0).any(0)
            edge, gap = signals(visible, radius, span, include_gap=bool(spec.gap_gain))
            emphasis = (spec.edge_gain * edge + spec.gap_gain * gap)[crop]
            visible, labels = visible[crop], labels[crop]
            origin = boxes.new_tensor([x1, y1, x1, y1])
        basis = proto[image, :, y1:y2, x1:x2].flatten(1)[None]
        step = max(1, max_pixels // ((x2 - x1) * (y2 - y1)))
        for lo in range(start, end, step):
            sel = slice(lo, min(lo + step, end))
            with torch.no_grad():
                idx = ids[sel]
                gt = (labels == idx[:, None, None] + 1).float() if overlap else labels[idx].float()
                weights = weight_map(gt, visible, emphasis, boxes[sel] - origin)
                denom = torch.where(area[sel] > 0, area[sel], 1.0)
            logits = torch.bmm(coeffs[sel][None], basis).reshape_as(gt)
            loss = F.binary_cross_entropy_with_logits(
                logits.float(), gt, weight=weights, reduction="none"
            )
            # 仍使用完整网格和连续框面积作分母，裁剪仅减少计算。
            total = total + (loss.sum((1, 2)) / (h * w) / denom).sum()
        start = end
    return total / a.numel()


def make_criterion(model: Any, spec: BoundarySpec) -> Any:
    """只为 YOLO11 风格的普通分割头注入，禁止静默改变 YOLO26 或端到端头。"""
    import torch
    from ultralytics.utils.loss import v8SegmentationLoss

    original = model.init_criterion()
    if not spec.enabled:
        return original
    keys = (
        "fg_mask",
        "masks",
        "target_gt_idx",
        "target_bboxes",
        "batch_idx",
        "proto",
        "pred_masks",
        "imgsz",
    )
    method = getattr(original, "calculate_segmentation_loss", None)
    if method is None or tuple(inspect.signature(method).parameters) != keys:
        raise ConfigError("当前 Ultralytics 分割损失接口与边界加权不兼容，请核对项目锁定版本")
    if type(original) is not v8SegmentationLoss:
        raise ConfigError("需要原生 v8SegmentationLoss 单分支实例分割头")
    ratio = model.args.mask_ratio
    spec.grid(ratio)

    class BoardCriterion(v8SegmentationLoss):
        active_batches = 0

        def calculate_segmentation_loss(self, *args, **kwargs):
            if not torch.is_grad_enabled():
                return super().calculate_segmentation_loss(*args, **kwargs)
            self.active_batches += 1
            return weighted_instance_loss(spec, ratio, self.overlap, *args, **kwargs)

    return BoardCriterion(model)


class BoundaryHook:
    """挂到 YOLO 包装器的 on_train_start，EMA 已创建，训练器的模型已完成预训练加载。"""

    def __init__(self, spec: BoundarySpec) -> None:
        self.spec = spec
        self.live = None

    def __call__(self, trainer: Any) -> None:
        from ultralytics.utils.torch_utils import unwrap_model

        model = unwrap_model(trainer.model)
        if (
            trainer.world_size > 1
            or trainer.args.compile
            or trainer.args.multi_scale
            or getattr(trainer.args, "resume", False)
        ):
            raise ConfigError("边界加权只支持单设备、固定分辨率、未编译的标准分割训练")
        if trainer.args.task != "segment" or trainer.data["names"] != {0: "board"}:
            raise ConfigError("仅适用于单类 board 分割")
        if trainer.ema is None or model is trainer.ema.ema:
            raise ConfigError("训练器没有独立 EMA")
        self.live = model.criterion = make_criterion(model, self.spec)

    def evidence(self, trainer: Any) -> dict[str, Any]:
        import ultralytics
        from ultralytics.utils.torch_utils import unwrap_model

        active = getattr(self.live, "active_batches", 0)
        if self.live is None or self.live is not getattr(
            unwrap_model(trainer.model), "criterion", None
        ):
            raise ConfigError("训练器未执行损失挂接或训练中丢失了挂接")
        if self.spec.enabled and not active:
            raise ConfigError("没有正样本批次执行加权分割，不能标为完成消融")
        return {
            "spec": asdict(self.spec),
            "mask_ratio": trainer.args.mask_ratio,
            "grid": self.spec.grid(trainer.args.mask_ratio),
            "active_batches": active,
            "ultralytics": ultralytics.__version__,
        }

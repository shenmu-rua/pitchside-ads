"""并集训练的逐像素目标、分组学习率和指数移动平均。"""

from __future__ import annotations

import copy
import math

from pitchside_ads.common.errors import ConfigError


def lr_multiplier(step: int, total: int, warmup: int, floor: float) -> float:
    """步数从 1 开始。前 warmup 步线性预热，最后一步到达最低学习率比例。"""
    if not (1 <= step <= total and 0 <= warmup < total and 0 < floor <= 1):
        raise ConfigError("步数、预热范围或学习率下限无效")
    if step <= warmup:
        return step / warmup
    start = max(1, warmup)
    phase = (step - start) / max(1, total - start)
    return floor + (1 - floor) * (1 + math.cos(math.pi * phase)) / 2


def union_loss(
    logits, targets, *, positive_weight: float, edge_gain: float, radius: int, modulation=None
):
    """交叉熵的边缘权重按全批归一，Dice 在全批像素上求一次，均在 FP32 计算。"""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 3 or targets.shape != logits.shape or not logits.numel():
        raise ConfigError("并集训练要求同尺寸的 B×H×W 非空预测与二元标签")
    logits, targets = logits.float(), targets.float()
    weights = None
    if modulation is not None:
        if edge_gain or modulation.shape != targets.shape or modulation.requires_grad:
            raise ConfigError("附加权重需逐像素、停止梯度且与边界权重互斥")
        weight = modulation.float()
        weights = weight / weight.mean()
    if edge_gain:
        # 图外补值不形成假边缘。max(x) - min(x) 同时保留内外边界。
        x = targets[:, None]
        size = 2 * radius + 1
        edge = F.max_pool2d(x, size, 1, radius) + F.max_pool2d(-x, size, 1, radius)
        weight = 1.0 + edge_gain * edge[:, 0]
        weights = weight / weight.mean()
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, weight=weights, pos_weight=logits.new_tensor(positive_weight)
    )
    probability = torch.sigmoid(logits)
    dice = 1.0 - (2 * (targets * probability).sum() + 1.0) / (
        targets.sum() + probability.sum() + 1.0
    )
    return bce, dice


def optimizer_for(model, *, lr: float, encoder_lr: float, weight_decay: float):
    """同一个 AdamW，预训练特征与新解码头使用独立的峰值学习率。"""
    import torch

    encoder = list(model.encoder.parameters())
    base = {id(p) for p in encoder}
    decoder = [p for p in model.parameters() if id(p) not in base]
    if not encoder or not decoder:
        raise ConfigError("预训练分支和解码分支都需包含参数")
    return torch.optim.AdamW(
        [{"params": encoder, "lr": encoder_lr}, {"params": decoder, "lr": lr}],
        weight_decay=weight_decay,
    )


class MovingAverage:
    """保存一套只用于选模和推理的权重，浮点缓冲区一起更新，计数器直接复制。"""

    def __init__(self, model, *, decay: float = 0.99, ramp: float = 100.0):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.ramp = decay, ramp
        self.step = 0

    def update(self, model) -> None:
        import torch

        self.step += 1
        alpha = self.decay * (1 - math.exp(-self.step / self.ramp))
        with torch.no_grad():
            current = model.state_dict()
            for name, old in self.model.state_dict().items():
                if old.is_floating_point():
                    old.lerp_(current[name], 1 - alpha)
                else:
                    old.copy_(current[name])

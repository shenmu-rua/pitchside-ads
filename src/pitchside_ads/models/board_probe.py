"""固定 DINOv2-S/14，按图块独立学习 16×16 个像素的线性分类器。"""

from __future__ import annotations

import pickle
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.models import dino_features as dino

ARCH = "dinov2-small-board-linear16-v1"
TASK = "segment"
STRIDE = 16
CHANNELS = 2 * dino.DIM
TRAINABLE = (CHANNELS + 1) * STRIDE**2


def identity() -> dict:
    return {
        "task": TASK,
        "model": dino.FILENAME,
        "semantic_sha256": dino.SHA256,
        "semantic_revision": dino.REVISION,
        "layers": [6, 12],
        "stride": STRIDE,
        "optimizer": "AdamW",
        "degrees": 4.0,
    }


def join(reader, head):
    """训练头和移动平均头共用同一个冻结读取器，避免复制整个骨干网络。"""
    import torch
    from torch import nn

    if reader.training or any(p.requires_grad for p in reader.parameters()):
        raise ConfigError("线性探针要求冻结且处于评估模式的特征读取器")

    class LinearProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.reader = reader
            self.head = head

        def forward(self, rgb):
            if (
                rgb.ndim != 4
                or rgb.shape[1] != 3
                or not rgb.numel()
                or not rgb.is_floating_point()
                or any(n % STRIDE for n in rgb.shape[-2:])
            ):
                raise ConfigError("线性探针要求高宽对齐 16 的非空浮点 B×3×H×W 输入")
            batch, _, height, width = rgb.shape
            with torch.no_grad():
                features = torch.cat(self.reader(rgb), dim=1)
            if features.shape != (batch, CHANNELS, height // STRIDE, width // STRIDE):
                raise ConfigError("冻结特征尺寸或图块排列与线性头不符")
            # 第 16*y+x 个通道恰好对应图块内的第 y 行、第 x 列。训练上采样没有插值。
            return torch.pixel_shuffle(self.head(features), STRIDE)[:, 0]

    return LinearProbe()


def build(features: dict):
    import torch

    reader = dino.frozen_reader(features, stride=STRIDE)
    if sum(p.numel() for p in reader.parameters()) != dino.PARAMETERS:
        raise ConfigError("冻结 DINOv2 参数总数不符")
    return join(reader, torch.nn.Conv2d(CHANNELS, STRIDE**2, kernel_size=1))


def load_checkpoint(path: Path, device, *, expected_arch: str):
    """从可信的本机训练产物离线重建。无需原预训练文件，禁止回读任意自定义对象。"""
    import torch

    if expected_arch != ARCH:
        raise ConfigError("模型卡的线性探针架构不符")
    try:
        state = torch.load(path, weights_only=True, map_location="cpu")
    except (OSError, EOFError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        raise ConfigError("无法读取线性探针权重") from exc
    if (
        not isinstance(state, dict)
        or state.get("arch") != ARCH
        or state.get("task") != TASK
        or state.get("classes") != ["board"]
        or type(state.get("epoch")) is not int
        or state["epoch"] <= 0
        or not isinstance(state.get("metrics"), dict)
        or not isinstance(state.get("args"), dict)
        or not isinstance(state.get("model"), dict)
    ):
        raise ConfigError("线性探针任务、类别或权重结构与模型卡不一致")
    args, params = state["args"], state["model"]
    try:
        identity_ok = all(
            canonical_json(args.get(k)) == canonical_json(v) for k, v in identity().items()
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError("无法核对线性探针的生效参数") from exc
    if (
        type(args.get("imgsz")) is not int
        or args["imgsz"] < 64
        or not identity_ok
        or not all(
            isinstance(k, str)
            and isinstance(t, torch.Tensor)
            and t.dtype == torch.float32
            and t.layout == torch.strided
            and t.device.type == "cpu"
            and torch.isfinite(t).all()
            for k, t in params.items()
        )
    ):
        raise ConfigError("线性探针预训练来源、输入参数或权重数值异常")
    features = {k.removeprefix("reader."): v for k, v in params.items() if k.startswith("reader.")}
    try:
        with torch.random.fork_rng(devices=[]):
            network = build(features)
        network.load_state_dict(params, strict=True)
    except (TypeError, RuntimeError) as exc:
        raise ConfigError("线性探针参数名称或尺寸不符") from exc
    return network.eval().to(device), args, {"epoch": state["epoch"], "metrics": state["metrics"]}


def load(path: Path, device, *, expected_arch: str):
    model, args, _ = load_checkpoint(path, device, expected_arch=expected_arch)
    return model, args

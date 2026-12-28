"""可见栏面整图语义分支与卷积解码器。在 P3 注入冻结图块特征的可训练投影。"""

from __future__ import annotations

from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models.board_union import (
    PHASE_ARCH,
    TASK,
    build_network,
    expand_projection,
    load_network,
)
from pitchside_ads.models.dino_features import SHA256, frozen_reader

ARCH = "yolo11s-dinov2-board-union-v1"
DETAIL_ARCH = "yolo11s-dinov2-board-phase-v1"


def context_arch(phase: bool, fusion: bool) -> str:
    if type(phase) is not bool or type(fusion) is not bool or (not phase and not fusion):
        raise ConfigError("整图语义实验要求四相位或语义融合")
    if not fusion:
        return PHASE_ARCH
    return DETAIL_ARCH if phase else ARCH


def join_context(local, reader):
    """只注册一份局部编码器，以 encoder 属性兼容现有优化器参数分组。"""
    import torch
    from torch import nn

    class ContextNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = local
            self.reader = reader
            self.adapter = nn.Sequential(
                nn.BatchNorm2d(768),
                nn.Conv2d(768, 128, 1, bias=False),
                nn.BatchNorm2d(128),
                nn.SiLU(inplace=True),
                nn.Conv2d(128, 64, 1, bias=False),
                nn.BatchNorm2d(64),
            )
            nn.init.constant_(self.adapter[-1].weight, 0.25)

        @property
        def encoder(self):
            return self.local.encoder

        def forward(self, x):
            features = torch.cat(self.reader(x), dim=1)
            return self.local(x, residual=self.adapter(features))

    return ContextNetwork()


def build_context(pretrained: Path | None, *, phase: bool, features: dict | None):
    """先建立相同种子的局部分支。关闭融合时不加载任何额外预训练权重。"""
    context_arch(phase, features is not None)
    local = build_network(pretrained)
    if phase:
        expand_projection(local)
    if features is None:
        return local
    reader = frozen_reader(features, stride=24 if phase else 16)
    return join_context(local, reader)


def load_context(path: Path, device, *, expected_arch: str):
    """只从完整训练产物重建。部署时无需预训练文件或网络连接。"""
    import torch

    if expected_arch == PHASE_ARCH:
        model, args = load_network(path, device, expected_arch=expected_arch)
        if args.get("fusion") is not False or args.get("phase") is not True:
            raise ConfigError("无语义对照的配置和权重不一致")
        return model, args
    if expected_arch not in (ARCH, DETAIL_ARCH):
        raise ConfigError("模型卡缺少有效的语义分支架构")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        not isinstance(state, dict)
        or state.get("arch") != expected_arch
        or state.get("task") != TASK
        or state.get("classes") != ["board"]
        or not isinstance(state.get("args"), dict)
        or not isinstance(state.get("model"), dict)
    ):
        raise ConfigError("语义分支的任务、模型结构或类别与模型卡不一致")
    args, parameters = state["args"], state["model"]
    phase = expected_arch == DETAIL_ARCH
    if (
        args.get("phase") is not phase
        or args.get("fusion") is not True
        or args.get("semantic_sha256") != SHA256
        or type(args.get("imgsz")) is not int
        or args["imgsz"] < 64
        or not all(
            isinstance(k, str) and isinstance(t, torch.Tensor) for k, t in parameters.items()
        )
    ):
        raise ConfigError("语义分支的预训练标识、输入或相位不匹配")
    features = {
        k.removeprefix("reader."): v for k, v in parameters.items() if k.startswith("reader.")
    }
    with torch.random.fork_rng(devices=[]):
        model = build_context(None, phase=phase, features=features)
    try:
        model.load_state_dict(parameters, strict=True)
    except RuntimeError as exc:
        raise ConfigError("语义模型回读缺少参数或尺寸不符") from exc
    return model.eval().to(device), args

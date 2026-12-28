"""面向可见广告栏的稠密分割头。依赖只在构建或推理时导入，不持久化 Python 模型对象。"""

from __future__ import annotations

from pathlib import Path

from pitchside_ads.common.errors import ConfigError

ARCH = "yolo11s-board-union-v1"
PHASE_ARCH = "yolo11s-board-phase-v1"
TASK = "segment"


def build_network(pretrained: Path | None = None):
    """从本地 YOLO11s-seg 取到 P3 融合层。载入训练结果时只需要已安装的离线架构。"""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from ultralytics.nn.tasks import SegmentationModel, load_checkpoint

    if pretrained is not None and not pretrained.is_file():
        raise ConfigError("缺少本地 YOLO11s-seg 初始化权重")
    # 高层 YOLO 包装器会写入进程级 CUDA 配置。此处只加载底层模型。
    if pretrained:
        base, _ = load_checkpoint(str(pretrained), device="cpu")
    else:
        base = SegmentationModel("yolo11s-seg.yaml", verbose=False)
    blocks = base.model[:17]
    if (
        not isinstance(base, SegmentationModel)
        or base.yaml.get("scale") != "s"
        or [b.f for b in blocks] != [-1] * 12 + [[-1, 6], -1, -1, [-1, 4], -1]
    ):
        raise ConfigError("需要 YOLO11s-seg 的多尺度特征结构")

    def conv(nin, nout, size=3):
        return nn.Sequential(
            nn.Conv2d(nin, nout, size, padding=size // 2, bias=False),
            nn.BatchNorm2d(nout),
            nn.SiLU(inplace=True),
        )

    class VisibleBoard(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = blocks.requires_grad_(True)
            self.context = conv(128, 64, 1)
            self.p2 = conv(128, 24, 1)
            self.p1 = conv(32, 12, 1)
            self.middle = nn.Sequential(conv(88, 48), conv(48, 32))
            self.detail = nn.Sequential(conv(44, 24), nn.Conv2d(24, 1, 1))
            nn.init.constant_(self.detail[-1].bias, -2.0)

        def forward(self, x, *, residual=None):
            # 保留主干中后续跨层连接和精细解码要用的四处输出。
            saved = {}
            size = x.shape[-2:]
            for index, block in enumerate(self.encoder):
                if block.f != -1:
                    x = [x if i == -1 else saved[i] for i in block.f]
                x = block(x)
                if index in (0, 2, 4, 6):
                    saved[index] = x
            context = self.context(x)
            if residual is not None:
                if (
                    residual.ndim != 4
                    or residual.shape[:2] != context.shape[:2]
                    or min(residual.shape[2:]) < 1
                    or not residual.is_floating_point()
                ):
                    raise ConfigError("上下文残差必须是对应批次的 64 通道浮点网格")
                context = context + F.interpolate(residual, size=context.shape[-2:], mode="nearest")
            context = F.interpolate(context, size=saved[2].shape[-2:], mode="nearest")
            mid = self.middle(torch.cat([context, self.p2(saved[2])], 1))
            mid = F.interpolate(mid, size=saved[0].shape[-2:], mode="nearest")
            logits = self.detail(torch.cat([mid, self.p1(saved[0])], 1))
            if logits.shape[1] == 4:
                return F.pixel_shuffle(logits.float(), 2)[:, 0]
            # 确定性训练时避免双线性反向中的原子加。只在推理时细化到原图。
            return F.interpolate(logits.float(), size=size, mode="nearest")[:, 0]

    return VisibleBoard()


def expand_projection(model):
    """将单相位末层升为四相位。必须早于构建优化器和 EMA。"""
    import torch
    from torch import nn

    old = model.detail[-1]
    if (
        not isinstance(old, nn.Conv2d)
        or (old.in_channels, old.out_channels, old.kernel_size) != (24, 1, (1, 1))
        or old.bias is None
    ):
        raise ConfigError("四相位迁移要求原始单通道投影")
    # 以 CPU 上的空层接收四份父权重，避免空层初始化推进后续随机数序列。
    with torch.random.fork_rng(devices=[]):
        new = nn.Conv2d(24, 4, 1, device="cpu", dtype=old.weight.dtype).to(old.weight.device)
    with torch.no_grad():
        new.weight.copy_(old.weight.expand_as(new.weight))
        new.bias.copy_(old.bias.expand_as(new.bias))
    new.weight.requires_grad_(old.weight.requires_grad)
    new.bias.requires_grad_(old.bias.requires_grad)
    model.detail[-1] = new.train(old.training)
    return model


def load_network(path: Path, device, *, expected_arch: str | None = None):
    """只反序列化张量和基本元数据，按版本严格重建并验证层名。"""
    import torch

    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        not isinstance(state, dict)
        or not isinstance(state.get("args"), dict)
        or type(state["args"].get("imgsz")) is not int
        or state["args"]["imgsz"] <= 0
        or not isinstance(state.get("model"), dict)
        or state.get("arch") not in (ARCH, PHASE_ARCH)
        or (expected_arch is not None and state["arch"] != expected_arch)
        or (
            "phase" in state["args"] and state["args"]["phase"] is not (state["arch"] == PHASE_ARCH)
        )
        or state.get("task") != TASK
        or state.get("classes") != ["board"]
    ):
        raise ConfigError("权重的稠密分割结构版本、任务或类别不符")
    with torch.random.fork_rng(devices=[]):
        model = build_network()
        if state["arch"] == PHASE_ARCH:
            expand_projection(model)
    try:
        model.load_state_dict(state["model"], strict=True)
    except RuntimeError as exc:
        raise ConfigError("权重参数与稠密分割网络不匹配") from exc
    return model.eval().to(device), state["args"]


def probability_map(model, image, imgsz: int, device, *, hflip: bool = False):
    """可选水平翻转。两次均完整还原原图概率，反向对齐后等权平均。"""
    if type(hflip) is not bool:
        raise ConfigError("hflip 必须是布尔值")
    pixels = _single_probability_map(model, image, imgsz, device)
    if hflip:
        import numpy as np

        # 奇数补边会左右不对称，必须先翻转原始 RGB，不能直接翻转补边后的张量。
        flipped = np.ascontiguousarray(image[:, ::-1])
        other = _single_probability_map(model, flipped, imgsz, device)
        pixels += other[:, ::-1]
        pixels *= 0.5
    return pixels


def _single_probability_map(model, image, imgsz: int, device):
    """RGB 输入，等比缩放并居中补边。移除补边后还原原图连续概率。"""
    import cv2
    import numpy as np
    import torch

    if type(imgsz) is not int or imgsz <= 0:
        raise ConfigError("图像长边须为正整数")
    if image.ndim != 3 or image.size == 0 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ConfigError("需要 uint8 格式 RGB 图像")
    height, width = image.shape[:2]
    scale = imgsz / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    dw, dh = (-w) % 32, (-h) % 32
    x, y = dw // 2, dh // 2
    padded = np.full((h + dh, w + dw, 3), 114, dtype=np.uint8)
    padded[y : y + h, x : x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    # inference_mode 仅关闭梯度。调用方可能在更外层开启了混合精度。
    with torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
        batch = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(device).float().div_(255)
        logits = model(batch)
        # sigmoid 会将正负无穷映射到 1 和 0。先检查包括补边在内的完整输出。
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (1, h + dh, w + dw)
            or not logits.is_floating_point()
            or not torch.isfinite(logits).all()
        ):
            raise ConfigError("稠密分割输出尺寸错误或含非有限值")
        pixels = logits[0, y : y + h, x : x + w].float().sigmoid().cpu().numpy()
    return cv2.resize(pixels, (width, height), interpolation=cv2.INTER_LINEAR)

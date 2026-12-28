"""离线 DINOv2 ViT-S/14 特征。仅构建网络时需要 PyTorch，不依赖远端代码。"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from pitchside_ads.common.errors import ConfigError

REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SHA256 = "1051e25b2ed69ddad24f3c41e7b6eed6e7f7d012103ea227e47eb82e87dc2050"
N_BYTES = 88_297_097
PATCH, DIM, HEADS, DEPTH = 14, 384, 6, 12


FILENAME = "dinov2-small.bin"
PARAMETERS = 22_056_576


def read_pretrained(path: Path) -> dict:
    """对即将反序列化的字节计算发布摘要，避免校验后又重新打开不同文件。"""
    import torch

    try:
        with path.open("rb") as stream:
            raw = stream.read(N_BYTES + 1)
    except OSError as exc:
        raise ConfigError("无法读取本地 DINOv2-S/14 权重") from exc
    if len(raw) != N_BYTES or hashlib.sha256(raw).hexdigest() != SHA256:
        raise ConfigError("DINOv2-S/14 的文件长度或 SHA-256 不符")
    return torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")


def patch_size(height: int, width: int, stride: int) -> tuple[int, int]:
    """把 P3 的步幅折到输入像素，按整图网格决定冻结分支尺寸，至少保留一个图块。"""
    if any(type(v) is not int or v < 1 for v in (height, width, stride)) or stride not in (16, 24):
        raise ConfigError("语义输入高宽须为正整数，图块在原分支的步幅限 16、24")
    return (
        max(1, (height + stride // 2) // stride) * PATCH,
        max(1, (width + stride // 2) // stride) * PATCH,
    )


def frozen_reader(state: dict, *, stride: int):
    """接受已经核对的 CPU 状态字典。训练时与整包回读共用相同网络。"""
    import torch
    from torch import nn
    from torch.nn import functional as F

    patch_size(1, 1, stride)
    if (
        not isinstance(state, dict)
        or not state
        or any(
            not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device.type != "cpu"
            for t in state.values()
        )
    ):
        raise ConfigError("语义分支需要完整的 FP32 CPU 状态字典")

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
            self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
            # 保留上游张量键名，严格回读，避免按顺序拼接权重。
            self.attention = nn.Module()
            self.attention.attention = nn.ModuleDict(
                {name: nn.Linear(DIM, DIM) for name in ("query", "key", "value")}
            )
            self.attention.output = nn.ModuleDict({"dense": nn.Linear(DIM, DIM)})
            self.layer_scale1 = nn.ParameterDict({"lambda1": nn.Parameter(torch.empty(DIM))})
            self.layer_scale2 = nn.ParameterDict({"lambda1": nn.Parameter(torch.empty(DIM))})
            self.mlp = nn.ModuleDict(
                {"fc1": nn.Linear(DIM, 4 * DIM), "fc2": nn.Linear(4 * DIM, DIM)}
            )

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            b, n, _ = tokens.shape
            x = self.norm1(tokens)
            q, k, v = (
                self.attention.attention[name](x).view(b, n, HEADS, DIM // HEADS).transpose(1, 2)
                for name in ("query", "key", "value")
            )
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            a = self.attention.output["dense"](a.transpose(1, 2).reshape(b, n, DIM))
            tokens = tokens + a * self.layer_scale1["lambda1"]
            value = self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(tokens))))
            return tokens + value * self.layer_scale2["lambda1"]

    class FrozenDinoV2Small(nn.Module):
        """输出经末层归一化的第 6、12 层网格。只读，不接受局部缺失的权重。"""

        def __init__(self):
            super().__init__()
            self.stride = stride
            # 只在 meta 上登记各层形状。载入已验证的 CPU 权重时不消耗训练随机数。
            with torch.device("meta"):
                self.embeddings = nn.Module()
                self.embeddings.cls_token = nn.Parameter(torch.empty(1, 1, DIM))
                self.embeddings.mask_token = nn.Parameter(torch.empty(1, DIM))
                self.embeddings.position_embeddings = nn.Parameter(torch.empty(1, 1370, DIM))
                self.embeddings.patch_embeddings = nn.ModuleDict(
                    {"projection": nn.Conv2d(3, DIM, PATCH, stride=PATCH)}
                )
                self.encoder = nn.Module()
                self.encoder.layer = nn.ModuleList(_Block() for _ in range(DEPTH))
                self.layernorm = nn.LayerNorm(DIM, eps=1e-6)
            try:
                self.load_state_dict(state, strict=True, assign=True)
            except (RuntimeError, TypeError) as exc:
                raise ConfigError("语义分支张量与 DINOv2-S/14 的参数不匹配") from exc
            self.requires_grad_(False).eval()
            self.register_buffer(
                "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
            )
            self.register_buffer(
                "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
            )

        def train(self, mode: bool = True):
            return super().train(False)

        def _position(self, h: int, w: int) -> torch.Tensor:
            p = self.embeddings.position_embeddings
            if h == w == 37:
                return p
            grid = p[:, 1:].reshape(1, 37, 37, DIM).permute(0, 3, 1, 2)
            grid = F.interpolate(grid.float(), size=(h, w), mode="bicubic", align_corners=False)
            return torch.cat((p[:, :1], grid.to(p.dtype).flatten(2).transpose(1, 2)), dim=1)

        @torch.no_grad()
        def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.numel() or not rgb.is_floating_point():
                raise ConfigError("语义特征需要非空的浮点 B×3×H×W RGB 张量")
            if not ((rgb >= 0) & (rgb <= 1)).all():
                raise ConfigError("语义输入的每个像素须在 [0,1] 内")
            target = patch_size(*rgb.shape[-2:], self.stride)
            x = rgb.float()
            if x.shape[-2:] != target:
                x = F.interpolate(
                    x, size=target, mode="bilinear", align_corners=False, antialias=True
                )
            x = (x - self.mean) / self.std
            e = self.embeddings
            x = e.patch_embeddings["projection"](x.to(e.cls_token.dtype))
            b, _, h, w = x.shape
            patches = x.flatten(2).transpose(1, 2)
            x = torch.cat((e.cls_token.expand(b, -1, -1), patches), dim=1) + self._position(h, w)
            maps = []
            for index, layer in enumerate(self.encoder.layer, start=1):
                x = layer(x)
                if index in (6, 12):
                    grid = self.layernorm(x)[:, 1:].transpose(1, 2).reshape(b, DIM, h, w)
                    maps.append(grid.contiguous())
            return maps[0], maps[1]

    return FrozenDinoV2Small()

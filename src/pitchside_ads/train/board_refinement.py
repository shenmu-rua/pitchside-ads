"""栏面二阶段训练的几何片段监督与停止梯度的背景调制。"""

from __future__ import annotations

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.train.board_optim import union_loss


def geometry(imgsz: int) -> tuple[int, int]:
    """相对 1920 的原图面积下限向上取整，方形邻域半径四舍五入。"""
    if type(imgsz) is not int or imgsz < 1:
        raise ConfigError("片段选择要求正整数长边")
    return (2048 * imgsz**2 + 1920**2 - 1) // 1920**2, (10 * imgsz + 960) // 1920


def fragment_mask(mask, imgsz: int):
    """选中较宽厚的八连通前景，同时加权邻近背景，避免误加权相邻栏面。"""
    import cv2
    import numpy as np

    if (
        not isinstance(mask, np.ndarray)
        or mask.ndim != 2
        or not mask.size
        or mask.dtype != np.uint8
        or mask.max() > 1
    ):
        raise ConfigError("区域选择需要非空 uint8 二值掩膜")
    minimum, radius = geometry(imgsz)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    chosen = (stats[:, cv2.CC_STAT_AREA] >= minimum) & (
        stats[:, cv2.CC_STAT_WIDTH] < 4 * stats[:, cv2.CC_STAT_HEIGHT]
    )
    chosen[0] = False
    count = int(chosen.sum())
    if not count:
        return np.zeros_like(mask), 0
    foreground = chosen.astype(np.uint8)[labels]
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    band = cv2.dilate(foreground, kernel)
    band[mask != 0] = 0
    return foreground | band, count


class RefinementObjective:
    """每次微调独有的计数器。无增益时保持原始目标和梯度不变。"""

    def __init__(self, args):
        self.args = args
        self.steps = 0
        self.fragment_steps = self.fragments = self.region_pixels = 0
        self.background_pixels = self.high_pixels = 0

    def prepare(self, masks, device):
        import numpy as np
        import torch

        if not self.args["fragment_gain"]:
            return None
        rows = [fragment_mask(mask, self.args["imgsz"]) for mask in masks]
        regions, counts = zip(*rows, strict=True)
        batch = np.stack(regions)
        count = sum(counts)
        self.fragments += count
        self.fragment_steps += int(count > 0)
        self.region_pixels += int(np.count_nonzero(batch))
        return torch.from_numpy(batch).to(device)

    def loss(self, logits, targets, aux):
        import torch

        fragment = self.args["fragment_gain"]
        background = self.args["background_gain"]
        if bool(fragment) != (aux is not None):
            raise ConfigError("困难片段开关与输入不匹配")
        self.steps += 1
        weights = None
        with torch.no_grad():
            if fragment:
                if aux.shape != targets.shape:
                    raise ConfigError("困难片段与训练标签须同尺寸")
                weights = 1.0 + fragment * aux.float()
            if background:
                negative = targets == 0
                self.background_pixels += negative.sum()
                self.high_pixels += (negative & (logits >= 0)).sum()
                factor = logits.float().sigmoid().square_().mul_(negative)
                weights = (1.0 if weights is None else weights) + background * factor
        return union_loss(
            logits,
            targets,
            positive_weight=self.args["positive_weight"],
            edge_gain=0,
            radius=self.args["radius_px"],
            modulation=weights,
        )

    def evidence(self) -> dict:
        area, radius = geometry(self.args["imgsz"])
        return {
            "refinement": {
                "steps": self.steps,
                "min_area": area,
                "band_radius": radius,
                "fragment_steps": self.fragment_steps,
                "fragments": self.fragments,
                "region_pixels": self.region_pixels,
                "background_steps": self.steps if self.args["background_gain"] else 0,
                "background_pixels": int(self.background_pixels),
                "background_at_half": int(self.high_pixels),
            }
        }

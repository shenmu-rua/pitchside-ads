"""单类栏面并集预测器。掩膜评估直接使用连续概率图。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models import board_context, board_probe
from pitchside_ads.models.board_union import ARCH, PHASE_ARCH, TASK, load_network, probability_map
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS


@PREDICTORS.register(
    "board-union",
    description="输出可见栏面原图概率，通用检测接口仅显示连通域外接框",
    requires=("ultralytics", "torch", "cv2"),
    extra="train",
    mask_kind="probability",
)
class BoardPredictor:
    """输入为 RGB 图或本地文件。每帧独立等比缩放，输出对齐原图像素。"""

    architectures = (ARCH, PHASE_ARCH)
    loader = staticmethod(load_network)

    def __init__(
        self,
        model: ModelEntry,
        *,
        conf: float = 0.5,
        imgsz: int = 0,
        device: str = "",
        hflip: bool = False,
    ):
        if (
            model.card.task != TASK
            or model.card.classes != ["board"]
            or model.card.arch not in self.architectures
        ):
            raise ConfigError("需要单类 board 稠密分割模型卡")
        if not 0 < conf < 1 or imgsz not in (0, model.card.imgsz):
            raise ConfigError("需要 (0, 1) 内的像素概率阈值，输入长边须与训练一致")
        if type(hflip) is not bool:
            raise ConfigError("hflip 必须是布尔值")
        self.arch = model.card.arch
        self.weights = model.weights
        self.conf = conf
        self.imgsz = model.card.imgsz
        self.device = device
        self.hflip = hflip
        self.network = None

    def predict_probabilities(self, image: Path | Image.Image):
        """原图上每个像素属于可见栏面的概率。预测时保持 FP32。"""
        import numpy as np
        import torch

        if self.network is None:
            device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            if device.isdecimal():
                device = f"cuda:{device}"
            model, args = self.loader(self.weights, torch.device(device), expected_arch=self.arch)
            if args["imgsz"] != self.imgsz:
                raise ConfigError("权重与模型卡的输入尺寸冲突")
            self.mask_device = str(next(model.parameters()).device)
            self.network = model
        if isinstance(image, Image.Image):
            pixels = np.asarray(image.convert("RGB"))
        else:
            with Image.open(image) as im:
                pixels = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        return probability_map(self.network, pixels, self.imgsz, self.mask_device, hflip=self.hflip)

    def predict(self, images: list[Path | Image.Image]) -> list[list[Detection]]:
        """供通用界面画框。分数为连通域最大像素概率，不能按实例分数解读。"""
        import cv2
        import numpy as np

        results = []
        for image in images:
            prob = self.predict_probabilities(image)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                (prob >= self.conf).astype(np.uint8), connectivity=8
            )
            scores = np.zeros(n, dtype=prob.dtype)
            np.maximum.at(scores, labels, prob)
            results.append(
                [
                    Detection("board", scores[i], x, y, x + w, y + h)
                    for i, (x, y, w, h, _) in enumerate(stats[1:], 1)
                ]
            )
        return results


@PREDICTORS.register(
    "board-context",
    description="从自包含的栏面权重回读整图语义融合模型或配对的四相位对照",
    requires=("ultralytics", "torch", "cv2"),
    extra="train",
    mask_kind="probability",
)
class BoardContextPredictor(BoardPredictor):
    architectures = (PHASE_ARCH, board_context.ARCH, board_context.DETAIL_ARCH)
    loader = staticmethod(board_context.load_context)


@PREDICTORS.register(
    "board-probe",
    description="离线读取仅使用冻结 DINOv2 特征和线性像素分类器的栏面概率模型",
    requires=("torch", "cv2"),
    extra="train",
    mask_kind="probability",
)
class BoardProbePredictor(BoardPredictor):
    architectures = (board_probe.ARCH,)
    loader = staticmethod(board_probe.load)

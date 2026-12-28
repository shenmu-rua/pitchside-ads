"""ultralytics 预测器：用 Ultralytics 加载训练出的权重做预测（ADR 0026）。

和训练器一样属于可选依赖组 train，只在方法内部导入 ultralytics。框架的输出（Results 对象）在这里换成统一的
预测结果：类别编号换成类别名，框取绝对像素坐标。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS


class ClassMismatchError(PitchsideError):
    """权重里记的类别表与模型说明不一致。"""


@PREDICTORS.register(
    "ultralytics",
    description="用 Ultralytics 加载权重做预测",
    requires=("ultralytics",),
    extra="train",
)
class UltralyticsPredictor:
    """Ultralytics 预测器。

    Args:
        model: 模型（平台传入）：权重和类别表。
        conf: 置信度阈值。
        iou: 非极大值抑制（NMS）的 IoU 阈值。
        imgsz: 输入尺寸；0 表示用模型训练时的尺寸。
        max_det: 每张图最多输出几个框。
        device: 设备，例如 "cpu"、"0"；空表示让框架自己选。
        batch: 每批几张图。
        rect: 按图片的比例只填充到 32 的倍数（Ultralytics 默认的做法，更快）；False 表示填成 imgsz×imgsz 的正方形，
            和导出的固定尺寸模型（ONNX、TensorRT）一样。核对导出结果时要用同样的输入（D7）。
    """

    def __init__(
        self,
        model: ModelEntry,
        *,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 0,
        max_det: int = 300,
        device: str = "",
        batch: int = 16,
        rect: bool = True,
    ) -> None:
        self.weights, self.classes = model.weights, list(model.card.classes)
        self.args = {
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz or model.card.imgsz,
            "max_det": max_det,
            "rect": rect,
            "verbose": False,
        }
        if device:
            self.args["device"] = device
        self.batch = batch
        self._yolo: Any = None

    def predict(self, images: list[Path | Image.Image]) -> list[list[Detection]]:
        """分批预测，每张图一个列表。"""
        yolo = self._load()
        found: list[list[Detection]] = []
        for start in range(0, len(images), self.batch):
            # 文件交路径；内存里的图像（Pillow，RGB）原样交给 Ultralytics，它自己会转换
            chunk = [
                p if isinstance(p, Image.Image) else str(p)
                for p in images[start : start + self.batch]
            ]
            for result in yolo.predict(chunk, **self.args):
                boxes = (
                    result.obb if getattr(result, "obb", None) is not None else result.boxes
                )  # 平台通用评估使用外接水平框
                rows = zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
                )
                found.append(
                    [Detection(self._class_name(k), float(s), *xyxy) for xyxy, s, k in rows]
                )
        return found

    @staticmethod
    def decode_rgb(image: Path) -> Image.Image:
        """单图归一化和叠图沿用验证时的路径解码，包括 16 位图、CMYK 与 EXIF。"""
        from ultralytics.utils.patches import imread

        bgr = imread(str(image))
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != "uint8":
            raise PitchsideError(f"无法按验证口径解码 {image.name}")
        return Image.fromarray(bgr[:, :, ::-1].copy())

    def predict_masks(self, image: Path | Image.Image) -> list[tuple[str, float, Any]]:
        """单帧实例的类别、置信度和原图大小的二值数组。保留遮挡孔，不经外接框或轮廓中转。"""
        yolo = self._load()
        if yolo.task != "segment":
            raise PitchsideError("只有 segment 权重能输出实例掩膜")
        (result,) = yolo.predict(
            image if isinstance(image, Image.Image) else str(image),
            retina_masks=True,
            half=False,
            save=False,
            **self.args,
        )
        boxes = result.boxes
        self.mask_device = str(boxes.conf.device)
        if not len(boxes):
            return []
        if result.masks is None or result.masks.shape != (len(boxes), *result.orig_shape):
            raise PitchsideError(f"{getattr(image, 'name', 'frame')} 的掩膜数量或尺寸与原图不匹配")
        # 先转到 CPU，再展开框内存储的稀疏掩膜，避免分配 N × H × W 的显存。
        pixels = result.masks.cpu().numpy().data
        return [
            (self._class_name(k), float(score), mask)
            for k, score, mask in zip(boxes.cls.tolist(), boxes.conf.tolist(), pixels, strict=True)
        ]

    def predict_quads(
        self, image: Path | Image.Image
    ) -> list[tuple[str, float, tuple[float, ...]]]:
        """返回原图像素系的四角点，保留框的朝向和置信度精度。"""
        yolo = self._load()
        if yolo.task != "obb":
            raise PitchsideError("只有 obb 权重能输出旋转框")
        (result,) = yolo.predict(
            image if isinstance(image, Image.Image) else str(image),
            half=False,
            save=False,
            **self.args,
        )
        boxes = result.obb
        if boxes is None:
            raise PitchsideError(f"{getattr(image, 'name', 'frame')} 没有返回旋转框结果")
        self.obb_device = str(boxes.conf.device)
        corners = boxes.xyxyxyxy.reshape(-1, 8).tolist()
        return [
            (self._class_name(k), float(score), tuple(points))
            for k, score, points in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), corners, strict=True
            )
        ]

    def _class_name(self, index: Any) -> str:
        """先检查编号。负下标和截断小数都会把错误的输出静默改成合法类别。"""
        if (
            type(index) not in (int, float)
            or not 0 <= index < len(self.classes)
            or int(index) != index
        ):
            raise ClassMismatchError("预测类别编号无效，须为类别表中非负的整数索引")
        return self.classes[int(index)]

    def _load(self) -> Any:
        """第一次用到时才加载权重，并核对权重里的类别表。"""
        if self._yolo is None:
            from ultralytics import YOLO

            loaded = YOLO(str(self.weights))
            names = loaded.names
            if (
                not isinstance(names, dict)
                or not all(type(k) is int for k in names)
                or names != dict(enumerate(self.classes))
            ):
                raise ClassMismatchError(
                    f"权重里的类别表是 {names}，模型说明里是 {self.classes}",
                    hint="权重可能被替换过，用 pitchside model show 核对",
                )
            self._yolo = loaded
        return self._yolo

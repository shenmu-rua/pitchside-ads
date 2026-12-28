"""原图栏面掩膜或裁剪图标志四角点。只使用对应的验证参数，推理不读取真值。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.eval.gate import EvalTarget, check_gate
from pitchside_ads.eval.metrics import MAX_DETS
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.predictor import load_predictor


def validation_source(model: str, calibration: str) -> tuple[EvalTarget, dict]:
    """解出一份成功验证及其输入。只允许用验证划分作推理复现和测速。"""
    target = check_gate(model, part="val")
    task = target.model.card.task
    if task == "segment":
        _, identity = board_masks._source(target)
        return target, board_masks._calibration(calibration, identity)
    if task == "obb":
        return target, logo_obb._freeze(calibration, logo_obb._identity(target))
    raise ConfigError("足球专项仅支持栏面分割与栏内标志四角点")


def _settings(entry: ModelEntry, validation: dict) -> tuple[dict, bool]:
    card = entry.card
    threshold = validation.get("threshold")
    ident = {
        "model": card.ref,
        "arch": card.arch,
        "task": card.task,
        "imgsz": card.imgsz,
        "predictor": card.predictor,
        "dataset": card.dataset,
        "dataset_fp": card.dataset_fp,
    }
    if (
        card.simulated
        or not card.predictor
        or validation.get("simulated") is not False
        or any(validation.get(k) != v for k, v in ident.items())
        or not validation.get("ref")
        or validation.get("ref") != validation.get("thresholds_from")
        or validation.get("part") != "val"
        or validation.get("operator") != ">="
        or validation.get("half") is not False
        or type(threshold) not in (int, float)
        or not 0 < threshold <= 1
    ):
        raise ConfigError("验证记录与模型身份、推理口径或阈值不一致")
    board = card.task == "segment" and card.classes == ["board"]
    logo = card.task == "obb" and card.classes == ["logo"]
    if not (board or logo):
        raise ConfigError("只接受单类栏面分割或标志四角点模型")
    dense = board and board_masks._probability_model(validation)
    params = validation.get("params")
    keys = board_masks._dense_keys(params) if dense else {"device", "imgsz"}
    if not dense:
        keys.update(("batch", "conf", "iou", "rect", "max_det"))
    if (
        not isinstance(params, dict)
        or set(params) != keys
        or not isinstance(params["device"], str)
        or type(params["imgsz"]) is not int
        or params["imgsz"] != card.imgsz
        or (board and (validation.get("retina_masks") is not (not dense) or threshold >= 1))
        or (
            not dense
            and (
                params["batch"] != 1
                or params["rect"] is not True
                or not 0 <= params["conf"] < threshold
                or not 0 < params["iou"] <= 1
                or type(params["max_det"]) is not int
                or params["max_det"] < 1
                or (logo and params["max_det"] != MAX_DETS)
            )
        )
    ):
        raise ConfigError("验证预筛参数、输入规格或几何模式不一致")
    if not entry.weights.is_file() or hash_file(entry.weights) != validation.get("weights_sha256"):
        raise ConfigError("推理权重与验证记录中的 SHA-256 不符")
    return dict(params), dense


class CalibratedPredictor:
    """接收已知来源的本地模型与校准记录。可切换设备，原有阈值和几何设置固定。"""

    def __init__(self, entry: ModelEntry, validation: dict, *, device: str | None = None):
        self.params, self.dense = _settings(entry, validation)
        if device is not None:
            self.params["device"] = device
        self.task = entry.card.task
        self.threshold = validation["threshold"]
        self.runner = load_predictor(entry, **self.params)
        self.decode_rgb = getattr(self.runner, "decode_rgb", None)
        if self.task == "segment":
            self._predict, _ = board_masks._mask_adapter(self.runner, self.dense)
        else:
            self._predict = getattr(self.runner, "predict_quads", None)
            if not callable(self._predict):
                raise ConfigError("预测器不支持原图四角点")

    @property
    def device(self) -> str:
        return self.runner.mask_device if self.task == "segment" else self.runner.obb_device

    def predict(self, path: Path | Image.Image, size: tuple[int, int]):
        """size 按宽、高传入。分割返回 bool 数组，标志返回按置信度稳定降序的四角点列表。"""
        width, height = size
        if min(width, height) < 1:
            raise ConfigError("输入尺寸必须为正")
        if isinstance(path, Image.Image):
            if path.mode != "RGB" or path.size != size:
                raise ConfigError("内存画面必须为 RGB 且宽高与声明一致")
            label = "frame"
        elif isinstance(path, Path):
            label = path.name
        else:
            raise ConfigError("仅接受本机路径或 RGB 画面")
        raw = self._predict(path)
        if self.task == "segment":
            return board_masks.binary_union((height, width), raw, self.threshold, dense=self.dense)
        return [
            {"quad": list(points), "score": score}
            for points, score, _ in logo_obb.ranked_logos(label, raw)
            if score >= self.threshold
        ]

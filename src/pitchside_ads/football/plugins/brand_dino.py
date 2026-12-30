"""对独立、裁正的广告标志区域进行离线品牌检索。"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.brand_gallery import BACKGROUND, local_file, local_path, read_gallery
from pitchside_ads.football.registry import STAGES

if TYPE_CHECKING:
    from PIL import Image

SIDE, STRIDE = 256, 16
GRID = SIDE // STRIDE


@dataclass(frozen=True)
class BrandMatch:
    """只有 matched 允许写入确认品牌。其余情况只保留候选证据。"""

    reason: str
    brand_id: str | None = None
    score: float | None = None
    margin: float | None = None
    best_id: str | None = None
    second_id: str | None = None
    second_score: float | None = None
    reference_sha256: str | None = None
    withheld: str | None = None

    def to_dict(self) -> dict:
        result = asdict(self)
        if self.withheld is None:
            del result["withheld"]
        return result


def suggestion_policy(value: dict) -> dict:
    """单独限制未校准图库的提示，不能开启自动确认。"""
    if (
        type(value) is not dict
        or value.keys() != {"min_score", "min_margin", "chroma_floor"}
        or not all(type(v) in (int, float) and 0 <= v <= 1 for v in value.values())
    ):
        raise ConfigError("近邻提示须明确指定 [0,1] 内的最低分数、分差和颜色强度")
    return dict(value)


def _chroma(image):
    from PIL import ImageStat

    rgb = ImageStat.Stat(image).mean
    mean = sum(rgb) / 3
    return tuple((x - mean) / 255 for x in rgb)


def _suggest(match, query, reference, policy):
    reason = None
    if match.score is None or match.score < policy["min_score"]:
        reason = "low_score"
    elif match.margin is None or match.margin <= 0 or match.margin < policy["min_margin"]:
        reason = "low_margin"
    elif (
        min(max(query) - min(query), max(reference) - min(reference)) >= policy["chroma_floor"]
        and sum(a * b for a, b in zip(query, reference, strict=True)) < 0
    ):
        reason = "color_conflict"
    if reason is None:
        return match
    return replace(match, best_id=None, second_id=None, reference_sha256=None, withheld=reason)


def _check_crop(crop: Image.Image) -> None:
    from PIL import Image

    if not isinstance(crop, Image.Image) or crop.mode != "RGB" or min(crop.size) < 1:
        raise ConfigError("品牌检索需要非空的 PIL RGB 裁正图")


def _prepare(crop: Image.Image):
    import numpy as np
    from PIL import Image

    _check_crop(crop)
    scale = SIDE / max(crop.size)
    w, h = (max(1, round(d * scale)) for d in crop.size)
    left, top = (SIDE - w) // 2, (SIDE - h) // 2
    canvas = Image.new("RGB", (SIDE, SIDE), BACKGROUND)
    canvas.paste(crop.resize((w, h), Image.Resampling.BICUBIC), (left, top))
    # 用交叠面积而非中心点决定权重，极细横幅也有有效图块。
    start = np.arange(GRID) * STRIDE
    dx = np.clip(np.minimum(start + STRIDE, left + w) - np.maximum(start, left), 0, STRIDE)
    dy = np.clip(np.minimum(start + STRIDE, top + h) - np.maximum(start, top), 0, STRIDE)
    return np.asarray(canvas), np.outer(dy, dx).astype(np.float32) / (w * h)


def _threshold(value: float | None, lo: int, hi: int) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ConfigError(f"品牌检索阈值须在 [{lo}, {hi}] 内")
    return float(value)


@STAGES.register(
    "brand-dino",
    description="用冻结 DINOv2-S/14 检索裁正标志，低分或品牌分差不足时拒识",
    requires=("torch", "numpy"),
    extra="train",
)
class BrandDino:
    def __init__(
        self,
        *,
        gallery: str = "",
        weights: str = "",
        threshold: float | None = None,
        margin: float | None = None,
        device: str = "cpu",
        batch: int = 8,
        gallery_sha256: str = "",
        excluded_sha256: tuple[str, ...] = (),
        suggestion: dict | None = None,
    ):
        if type(batch) is not int or batch <= 0:
            raise ConfigError("品牌检索 batch 须为正整数")
        if not isinstance(device, str) or not re.fullmatch(
            r"cpu|(?:cuda:)?(?:0|[1-9][0-9]*)", device
        ):
            raise ConfigError("品牌检索设备须为 cpu、显卡编号或 cuda:编号")
        self._device = f"cuda:{device}" if device.isdigit() else device
        self._batch = batch
        self._threshold = _threshold(threshold, -1, 1)
        self._margin = _threshold(margin, 0, 2)
        self._suggestion = suggestion_policy(suggestion) if suggestion is not None else None
        self._colors = {}
        if suggestion is not None and (threshold is not None or not gallery_sha256):
            raise ConfigError("拒识提示仅适用于固定摘要的未校准图库")
        if (threshold is None) != (margin is None):
            raise ConfigError("相似度和分差阈值须同时提供或同时省略")
        self._weights = local_path(weights) if weights != "" else None
        self._sha, self._references = read_gallery(gallery, gallery_sha256, excluded_sha256)
        self._pinned = bool(gallery_sha256)
        self._excluded = hashlib.sha256("".join(sorted(set(excluded_sha256))).encode()).hexdigest()
        self._groups = []
        self._model_sha = self._revision = None
        if not self._references:
            return

        # 按品牌和摘要有序，组内并列时 argmax 选择摘要最小者。
        start = 0
        for brand, items in groupby(self._references, key=lambda ref: ref.brand_id):
            end = start + sum(1 for _ in items)
            self._groups.append((brand, start, end))
            start = end
        try:
            self._index()
        except ImportError as exc:
            raise ConfigError(
                "有图库时品牌检索需要 Pillow、NumPy 和 PyTorch，并且必须能解码品牌图片"
            ) from exc

    def _index(self) -> None:
        import numpy as np
        import torch

        from pitchside_ads.common import paths
        from pitchside_ads.models import dino_features as dino

        if self._device != "cpu":
            index = self._device.split(":")[1]
            if not torch.cuda.is_available() or index not in map(
                str, range(torch.cuda.device_count())
            ):
                raise ConfigError("指定的品牌检索 CUDA 设备不可用")
        seen = set()
        encoded = []
        for i in range(0, len(self._references), self._batch):
            crops = []
            for ref in self._references[i : i + self._batch]:
                crop = ref.read()
                if self._suggestion:
                    self._colors[ref.sha256] = _chroma(crop)
                key = crop.size, hashlib.sha256(crop.tobytes()).digest()
                if key in seen:
                    raise ConfigError("品牌图库包含像素相同的重复素材")
                seen.add(key)
                crops.append(crop)
            if i == 0:
                path = self._weights or local_path(str(paths.pretrained_dir() / dino.FILENAME))
                state = dino.read_pretrained(local_file(path))
                self._reader = dino.frozen_reader(state, stride=STRIDE).eval().to(self._device)
                self._model_sha, self._revision = dino.SHA256, dino.REVISION
                del state
            encoded.append(self._encode(crops))
        self._features = np.concatenate(encoded)

    def _encode(self, crops: Sequence[Image.Image]):
        import numpy as np
        import torch

        from pitchside_ads.models.dino_features import DIM

        pixels, areas = zip(*map(_prepare, crops), strict=True)
        device = torch.device(self._device)
        with torch.inference_mode(), torch.autocast(device.type, enabled=False):
            rgb = (
                torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).to(device, torch.float32)
                / 255
            )
            weights = torch.from_numpy(np.stack(areas)).to(device, torch.float32)
            _, grid = self._reader(rgb)
            if grid.shape != (len(crops), DIM, GRID, GRID):
                raise ConfigError("品牌 DINOv2 特征网格尺寸不符")
            pooled = (grid * weights[:, None]).sum(dim=(2, 3)).to("cpu", torch.float64).numpy()
        lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(lengths).all() or (lengths == 0).any():
            raise ConfigError("品牌 DINOv2 特征为零或非有限值")
        return pooled / lengths

    def _decide(self, scores) -> BrandMatch:
        ranked = []
        for brand, start, end in self._groups:
            index = start + int(scores[start:end].argmax())
            ranked.append((float(scores[index]), brand, self._references[index].sha256))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        best, best_id, digest = ranked[0]
        if len(ranked) == 1:
            return BrandMatch("single_brand", score=best, best_id=best_id, reference_sha256=digest)
        second, second_id, _ = ranked[1]
        gap = best - second
        if self._threshold is None or self._margin is None:
            reason = "uncalibrated"
        elif best < self._threshold:
            reason = "low_score"
        elif gap == 0:
            reason = "tie"
        elif gap < self._margin:
            reason = "low_margin"
        else:
            reason = "matched"
        return BrandMatch(
            reason=reason,
            brand_id=best_id if reason == "matched" else None,
            score=best,
            margin=gap,
            best_id=best_id,
            second_id=second_id,
            second_score=second,
            reference_sha256=digest,
        )

    def match(self, crops: Sequence[Image.Image], *, descriptors=None) -> list[BrandMatch]:
        """顺序与输入相同，实例不保存上一帧的候选。"""
        if not isinstance(crops, Sequence) or isinstance(crops, (bytes, str)):
            raise ConfigError("品牌检索需要 PIL RGB 裁正图序列")
        if not self._references:
            for crop in crops:
                _check_crop(crop)
            return [BrandMatch("no_gallery") for _ in crops]
        import numpy as np

        results = []
        for i in range(0, len(crops), self._batch):
            query = self._encode(crops[i : i + self._batch])
            scores = np.einsum("bd,nd->bn", query, self._features).clip(-1, 1)
            for crop, row, vector in zip(crops[i : i + self._batch], scores, query, strict=True):
                match = self._decide(row)
                if self._suggestion:
                    color, ref = _chroma(crop), self._colors[match.reference_sha256]
                    if descriptors is not None:
                        descriptors.append((match.best_id, vector.copy(), color, ref))
                    match = _suggest(match, color, ref, self._suggestion)
                results.append(match)
        return results

    __call__ = match

    @property
    def brand_ids(self) -> tuple[str, ...]:
        return tuple(brand for brand, _, _ in self._groups)

    def evidence(self) -> dict:
        return {
            "schema": "football-brand-evidence-v1",
            **({"suggestion": dict(self._suggestion)} if self._suggestion else {}),
            "feature_version": "dino-s14-l12-area-v1",
            "gallery_sha256": self._sha,
            "gallery_pinned": self._pinned,
            "exclusions_sha256": self._excluded,
            "references": len(self._references),
            "brands": len(self._groups),
            "model_sha256": self._model_sha,
            "revision": self._revision,
            "threshold": self._threshold,
            "margin": self._margin,
            "device": self._device,
            "batch": self._batch,
        }

"""Fail closed on unseen broadcasts. Text is checked against the full pinned gallery."""

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.export_verify import text_lexicon
from pitchside_ads.football.plugins.adaptive_ocr import _key, _Reader
from pitchside_ads.football.registry import STAGES


@STAGES.register(
    "cross-gallery",
    description="跨场图库独立读字、别名纠错和视觉拒识",
    requires=("numpy", "cv2", "onnxruntime"),
    extra="onnx",
)
class CrossGallery:
    def __init__(
        self,
        *,
        gallery_sha256: str,
        sha256: str,
        min_exact: float,
        min_length: int,
        aliases: dict,
        graphics: dict | None = None,
        exclude_words: list | None = None,
    ):
        try:
            self.words = text_lexicon(
                dict(
                    gallery_sha256=gallery_sha256,
                    sha256=sha256,
                    min_exact=min_exact,
                    min_length=min_length,
                    aliases=aliases,
                    **({"exclude_words": exclude_words} if exclude_words is not None else {}),
                    **({"graphics": graphics} if graphics is not None else {}),
                )
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        self.gallery_sha256 = gallery_sha256
        self.sha256 = sha256
        self.minimum = min_exact
        self.names = set(aliases)
        self.excluded = set(exclude_words or [])
        self.reader = None
        self.graphics = None
        if graphics is not None:
            args = STAGES.check_params("graphic-hints", graphics, where="cross-gallery")
            self.graphics = STAGES.get("graphic-hints")(**args)

    def bind(self, weights, brand_ids, gallery_sha256):
        if not weights or set(brand_ids) != self.names or gallery_sha256 != self.gallery_sha256:
            raise ConfigError("跨场文字模式需要匹配的品牌图库及本地 OCR 权重")
        self.reader = _Reader(weights, self.sha256)

    def __call__(self, patch, match):
        import cv2
        import numpy as np

        if (
            self.reader is None
            or match.get("brand_id") is not None
            or "ocr" in match
            or "temporal" in match
        ):
            raise ConfigError("跨场文字模式只接受未确认的单帧匹配")
        image = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        views = {
            "original": image,
            "padded": cv2.copyMakeBorder(image, 2, 2, 4, 4, cv2.BORDER_REPLICATE),
            "contrast": cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2BGR),
        }
        hits = {}
        blocked = None
        original = match.get("best_id")
        for name, crop in views.items():
            raw, score = self.reader(crop)
            word = _key(raw)
            if (
                word in self.excluded
                and self.minimum <= score <= 1
                and (blocked is None or score > blocked["score"])
            ):
                blocked = dict(word=word, score=score)
            brand = self.words.get(word)
            if (
                brand
                and self.minimum <= score <= 1
                and (brand not in hits or hits[brand]["score"] < score)
            ):
                hits[brand] = dict(word=word, brand_id=brand, view=name, score=score)
        match.update(best_id=None, second_id=None, reference_sha256=None)
        match.setdefault("withheld", "unverified_visual")
        if blocked:
            match["excluded_text"] = blocked
            return
        if len(hits) == 1:
            brand, hint = next(iter(hits.items()))
            hint["action"] = (
                "adds" if not original else ("agrees" if original == brand else "corrects")
            )
            match["text_hint"] = hint
        if self.graphics and len(hits) <= 1:
            self.graphics.collect(patch, match)

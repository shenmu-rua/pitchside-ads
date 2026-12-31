"""Match against exact text anchors in this recording and optional fixed geometric templates."""

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.export_verify import graphic_anchors, graphic_choice, graphic_policy
from pitchside_ads.football.registry import STAGES


def _signature(image):
    import cv2
    import numpy as np

    v = cv2.resize(image, (25, 10), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(v, cv2.COLOR_RGB2GRAY)
    a = gray[:, :24]
    light = np.packbits(a > a.mean())
    edges = np.packbits(gray[:, 1:] > a)
    color = np.rint(v.mean(axis=(0, 1))).astype(np.uint8)
    return (light.tobytes() + edges.tobytes() + color.tobytes()).hex()


@STAGES.register(
    "graphic-hints",
    description="从本录像文字证据或独立几何模板匹配图形候选",
    requires=("numpy", "cv2"),
    extra="infer",
)
class GraphicHints:
    def __init__(
        self,
        *,
        min_similarity: float,
        min_margin: float,
        max_chroma: float,
        max_anchors: int,
        shapes: list | None = None,
    ):
        try:
            self.policy = graphic_policy(
                dict(
                    min_similarity=min_similarity,
                    min_margin=min_margin,
                    max_chroma=max_chroma,
                    max_anchors=max_anchors,
                    **({"shapes": shapes} if shapes is not None else {}),
                )
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        self.pending = []

    def collect(self, patch, match):
        import numpy as np

        image = np.asarray(patch)
        h, w = image.shape[:2]
        if (
            min(w, h) < 6
            or "graphic_hint" in match
            or match.get("brand_id") is not None
            or np.ptp(image, axis=(0, 1)).max() < 16
        ):
            return
        if "text_hint" in match:
            match["graphic_anchor"] = _signature(image)
            return
        trims = (
            (0, 0, 0, 0),
            (0, 0, 8, 0),
            (0, 0, 0, 8),
            (8, 8, 8, 8),
            (14, 0, 0, 0),
            (0, 14, 0, 0),
            (0, 0, 16, 0),
            (0, 0, 0, 16),
        )
        codes = [
            _signature(image[h * t // 100 : h - h * b // 100, w * left // 100 : w - w * r // 100])
            for t, b, left, r in trims
        ]
        self.pending.append((match, codes))

    def __call__(self, frames, *, check):
        anchors = graphic_anchors(frames, self.policy["max_anchors"])
        try:
            if not anchors and not self.policy.get("shapes"):
                return
            for match, codes in self.pending:
                check()
                hint = graphic_choice(codes, anchors, self.policy)
                if hint:
                    match["graphic_hint"] = hint
        finally:
            self.pending.clear()

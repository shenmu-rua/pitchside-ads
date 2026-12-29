"""按播出版本的归一化布局确认深色队名、红色比分和浅色时钟同时存在。"""

from itertools import pairwise

from PIL import Image, ImageStat

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES


@STAGES.register("scoreboard", description="按四个相邻色块的对比度识别比分条")
class Scoreboard:
    def __init__(
        self,
        *,
        columns: list[float],
        top: float,
        bottom: float,
        contrast: float,
        before_inference: bool = False,
    ):
        if type(before_inference) is not bool:
            raise ConfigError("推理前遮挡须为布尔值")
        self.before_inference = before_inference
        if (
            not isinstance(columns, list)
            or len(columns) != 5
            or not all(
                type(v) in (int, float) and 0 <= v <= 1 for v in [*columns, top, bottom, contrast]
            )
            or any(a >= b for a, b in pairwise(columns))
            or top >= bottom
            or contrast == 0
        ):
            raise ConfigError("比分条需要五个递增列边界、有效的上下边界和正对比度")
        self.columns = tuple(columns)
        self.top, self.bottom, self.contrast = top, bottom, contrast

    def __call__(self, image: Image.Image) -> tuple[int, int, int, int] | None:
        if image.mode != "RGB":
            raise ConfigError("比分条识别需要 RGB 原帧")
        xs = [round(x * image.width) for x in self.columns]
        top, bottom = round(self.top * image.height), round(self.bottom * image.height)
        if top == bottom or len(set(xs)) != len(xs):
            return None
        left, score, right, clock = [
            ImageStat.Stat(image.crop((a, top, b, bottom))).mean for a, b in pairwise(xs)
        ]
        delta = self.contrast * 255
        if score[0] - max(score[1:]) < delta or min(clock) - max(*left, *right) < delta:
            return None
        return xs[0], top, xs[-1], bottom

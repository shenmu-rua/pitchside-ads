"""对整帧可见栏面并集做面积筛选，阈值由调用者显式指定。"""

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES


@STAGES.register("board-visibility", description="过滤不足指定画面占比的整帧栏面预测")
class BoardVisibility:
    def __init__(self, *, min_area_ratio: float) -> None:
        if type(min_area_ratio) not in (float, int) or not 0 < min_area_ratio <= 1:
            raise ConfigError("栏面最小面积占比须在 (0, 1] 内")
        self.min_area_ratio = float(min_area_ratio)

    def __call__(self, pixels: int, total: int) -> bool:
        if (
            type(pixels) is not int
            or type(total) is not int
            or total <= 0
            or not 0 <= pixels <= total
        ):
            raise ConfigError("无效的栏面或画面像素数")
        return pixels / total >= self.min_area_ratio

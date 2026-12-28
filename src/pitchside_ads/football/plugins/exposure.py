"""注册足球曝光核算阶段。规则和费率随每次核算传入。"""

from pitchside_ads.football.exposure import compute
from pitchside_ads.football.registry import STAGES


@STAGES.register("exposure", description="合并同品牌露出，计算等效时长并按已提供的费率估值")
class ExposureStage:
    __call__ = staticmethod(compute)

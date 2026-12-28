"""预测器表 PREDICTORS 与预测器约定（ADR 0026）。

“这个模型怎么加载、怎么跑起来、输出怎么转成统一格式”是关于模型的知识，不是关于评估的知识：评估是它的
第一个使用者，推理（D8）也会用到它。所以预测器放在模型归档模块里。约定只有一个方法：

    predict(images) -> list[list[Detection]]   每张图一个预测列表，顺序与输入一致（图片是文件或内存里的图像）

预测器是类，用 @PREDICTORS.register 登记；__init__ 的第一个参数是模型（ModelEntry），由平台传入，
其余参数（置信度、NMS 的 IoU、输入尺寸……）写在 * 之后。依赖第三方库的预测器用 requires 声明。
哪个模型用哪个预测器，由训练它的训练器声明，写在模型说明的 predictor 字段里。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.registry import Registry, import_all
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.prediction import Detection

PREDICTORS = Registry("预测器")


class PredictorUnavailableError(PitchsideError):
    """模型没有写明预测器，或者预测器需要的库没有安装。"""


class Predictor(Protocol):
    """预测器约定：评估和推理只认这一个方法。"""

    def predict(self, images: list[Path | Image.Image]) -> list[list[Detection]]:
        """对一批图片做预测；每张图一个列表，顺序与输入一致。

        图片可以是文件，也可以是内存里的 Pillow 图像（RGB、显示方向），比如从视频里取出的一帧（D8）。
        """
        ...


def load_predictor(entry: ModelEntry, name: str | None = None, **params: Any) -> Predictor:
    """为一个模型准备预测器：名字默认取模型说明里的 predictor，参数按函数签名校验。

    Raises:
        PredictorUnavailableError: 模型说明里没有写预测器（又没有指定），或者需要的库没装。
        NotRegisteredError: 没有这个预测器。
        ConfigError: 参数不对。
    """
    name = name or entry.card.predictor
    if not name:
        raise PredictorUnavailableError(
            f"模型 {entry.card.ref} 的说明里没有写用哪个预测器",
            hint="用 --predictor 指定，例如 demo",
        )
    PREDICTORS.entry(name)
    missing = PREDICTORS.missing(name)
    if missing:
        extra = PREDICTORS.entry(name).meta.get("extra", "")
        how = f"执行 uv sync --extra {extra}" if extra else f"安装 {'、'.join(missing)}"
        raise PredictorUnavailableError(
            f"预测器 {name} 需要 {'、'.join(missing)}，当前环境没有安装", hint=how
        )
    checked = PREDICTORS.check_params(name, params, where=f"预测器 {name} 的参数")
    return PREDICTORS.get(name)(entry, **checked)


import_all("pitchside_ads.models.predictors", into=PREDICTORS)  # 隔离导入：一个预测器坏了，其余照常

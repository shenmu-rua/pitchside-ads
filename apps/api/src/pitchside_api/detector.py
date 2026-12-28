"""检测器（FR-W3、D9-web 第 6 节）：所有检测都经过这一个对象。

- 模型只在启动和切换时加载一次（plan_inference：找模型、读阈值、准备预测器与绘制、预热），之后每次检测复用；
- 预测器不保证线程安全，所以预测和绘制放在一把锁里，同一时间只有一张图在里面（单图接口和批量任务都一样）；
- 切换模型时，新模型在锁外加载：加载的几秒里旧模型照常检测，加载好了再在锁里换上；
- 一张图怎样检测，完全交给核心库：predict_frame（按每类阈值过滤）、render_frame（中文标签、统一配色）。
  这里不调用预测器、不过滤阈值、不画框，所以同一张图和 pitchside infer run 的结果完全一致（FR-W14）。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from pitchside_ads.infer.config import parse_infer_config
from pitchside_ads.infer.frames import Frame
from pitchside_ads.infer.service import InferPlan, plan_inference, predict_frame, render_frame
from pitchside_ads.infer.sources.files import load_image
from pitchside_ads.models.prediction import Detection
from pitchside_api.errors import ApiError

NO_MODEL_HINT = "先训练一个模型并在验证集上选好阈值，再在“模型”页选为当前模型"


@dataclass(frozen=True)
class LoadedModel:
    """正在用的模型：写进每条历史记录的就是这些（FR-W7）。"""

    ref: str
    display_name: str
    backend: str
    classes: tuple[str, ...]
    thresholds: dict[str, float]
    names: dict[str, str]  # 类别 → 显示名，与画在图上的一致


@dataclass(frozen=True)
class Outcome:
    """一张图的检测结果。"""

    model: LoadedModel
    detections: list[Detection]
    rendered: Image.Image
    width: int
    height: int


def inference_config(ref: str, backend: str | None) -> dict:
    """Web 后端的推理配置：和 configs/infer/*.yaml 是同一种东西。

    帧源随便写一个：后端不从帧源读帧，每张上传的图自己包装成帧。输出声明一个“需要画好的图”的 images：
    render_frame 只在有这样的输出时才画；这个输出不会被打开，不往任何地方写文件。
    """
    return {
        "source": {"type": "image", "params": {"path": "（Web 后端不从帧源读帧）"}},
        "model": ref,
        "backend": backend or "",
        "outputs": [{"type": "images"}],
    }


class Detector:
    """检测器：加载一次，串行预测。"""

    def __init__(self) -> None:
        self._predict = threading.Lock()  # 同一时间只有一张图在预测器里
        self._switch = threading.Lock()  # 同一时间只加载一个模型
        self._plan: InferPlan | None = None
        self._model: LoadedModel | None = None
        self.loads = 0  # 加载过几次模型（测试用它确认“不是每次请求都加载”）

    @property
    def model(self) -> LoadedModel | None:
        """当前模型；还没有加载任何模型时为 None。"""
        return self._model

    def load(self, ref: str, backend: str | None = None) -> LoadedModel:
        """加载模型并换成当前模型。

        Raises:
            ModelNotFoundError、ConfigError、PredictorUnavailableError: 模型、阈值、后端有问题（核心库的错误）。
        """
        with self._switch:
            config = parse_infer_config(
                inference_config(ref, backend), name="api", where="Web 后端"
            )
            plan = plan_inference(config)  # 加载权重、预热：在预测锁之外，加载期间旧模型照常检测
            card = plan.model.card
            model = LoadedModel(
                ref=card.ref,
                display_name=card.display_name,
                backend=config.backend or card.predictor,
                classes=tuple(card.classes),
                thresholds=dict(plan.thresholds),
                names=dict(plan.renderer.names),
            )
            with self._predict:
                self._plan, self._model = plan, model
            self.loads += 1
            return model

    def detect(self, path: Path) -> Outcome:
        """检测一张已经存好的图。带上路径：预测器拿到的输入与命令行的图片帧源完全相同。

        Raises:
            ApiError: 还没有可用的模型（503）。
        """
        image = load_image(path)  # 按 EXIF 转正、转 RGB：与命令行读图的方式相同
        with self._predict:
            if self._plan is None or self._model is None:
                raise ApiError(503, "还没有可用的模型", hint=NO_MODEL_HINT)
            plan, model = self._plan, self._model
            frame = Frame(image, 0, 0.0, path.name, path=path)
            detections = predict_frame(plan, frame)
            rendered = render_frame(plan, frame, detections)
        if rendered is None:  # 配置里声明了需要画好的图的输出，不会走到这里
            raise RuntimeError("核心库没有画图：推理配置里缺少需要画好的图的输出")
        return Outcome(model, detections, rendered, image.width, image.height)

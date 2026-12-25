"""模型列表的显示数据（FR-D3、FR-D4）：只读模型说明，不加载权重。

每个模型：显示名、别名、数据集、mAP50、阈值是否齐全、这台电脑上能用哪些后端。没有阈值的模型可以看到、不能选，
并写明原因和办法。后端：模型说明里的预测器；导出过 ONNX 时加上 onnx；编译过引擎时加上 tensorrt。
依赖没装的后端灰掉，并说明怎么装。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from odplatform.common.errors import OdpError
from odplatform.data.core.config import load_dataset_config
from odplatform.models.catalog import ModelEntry, list_models
from odplatform.models.predictor import PREDICTORS

EXPORT_BACKENDS = (("onnx", "onnx"), ("tensorrt", "tensorrt"))  # （导出格式，运行它的预测器）


@dataclass(frozen=True)
class BackendOption:
    """一个后端：名字、能不能用、不能用的原因。"""

    name: str
    available: bool
    reason: str = ""


@dataclass(frozen=True)
class ModelOption:
    """模型列表里的一行。"""

    entry: ModelEntry
    backends: list[BackendOption] = field(default_factory=list)
    reason: str = ""  # 不能选的原因；能选时为空
    names: dict[str, str] = field(
        default_factory=dict
    )  # 类别的显示名（数据集配置里的 display_names）

    @property
    def ref(self) -> str:
        return self.entry.card.ref

    @property
    def selectable(self) -> bool:
        return not self.reason

    @property
    def label(self) -> str:
        """下拉框里显示的文字：别名优先；mAP50 等写在下面的说明里，下拉框不会太宽。"""
        card = self.entry.card
        name = card.aliases[0] if card.aliases else card.display_name
        return name + ("（不能用）" if self.reason else "")


def backend_options(entry: ModelEntry) -> list[BackendOption]:
    """这个模型在这台电脑上能用的后端。"""
    names = [entry.card.predictor] if entry.card.predictor else []
    formats = {record["format"] for record in entry.card.exports}
    names += [
        predictor for fmt, predictor in EXPORT_BACKENDS if fmt in formats and predictor not in names
    ]
    options = []
    for name in names:
        if name not in PREDICTORS:
            options.append(BackendOption(name, False, f"没有名为 {name} 的预测器"))
            continue
        missing = PREDICTORS.missing(name)
        extra = PREDICTORS.entry(name).meta.get("extra", "")
        how = f"：uv sync --all-packages --extra {extra}" if extra else ""
        options.append(
            BackendOption(
                name, not missing, f"需要安装 {'、'.join(missing)}{how}" if missing else ""
            )
        )
    return options


def display_names(dataset: str) -> dict[str, str]:
    """类别的显示名：读数据集配置；配置不在（比如模型拷到了另一台电脑）时返回空表，界面上用类别名。"""
    try:
        return dict(load_dataset_config(dataset.partition("@")[0]).display_names)
    except OdpError:
        return {}


def model_options() -> list[ModelOption]:
    """全部模型，新的在前。"""
    options = []
    for entry in list_models():
        card = entry.card
        backends = backend_options(entry)
        missing = [c for c in card.classes if c not in card.thresholds]
        if missing:
            reason = f"没有 {'、'.join(missing)} 的推理阈值：先在验证集上评估并选阈值（odp eval errors <评估> --apply-thresholds）"
        elif not backends:
            reason = "模型说明里没有写用哪个预测器，也没有导出记录"
        else:
            reason = ""
        options.append(ModelOption(entry, backends, reason, display_names(card.dataset)))
    return options

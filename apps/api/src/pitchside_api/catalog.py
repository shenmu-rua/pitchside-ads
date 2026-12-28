"""模型列表的显示数据（FR-W9）：只读模型说明，不加载权重。

每个模型：显示名、别名、数据集、指标、类别与显示名、阈值是否齐全、这台服务器上能用哪些后端、是不是当前模型。
没有阈值的模型可以看到、不能选，写明原因和办法。后端：模型说明里的预测器；导出过 ONNX 时加上 onnx；
编译过引擎时加上 tensorrt。依赖没装的后端标为不可用，并说明怎么装。
"""

from __future__ import annotations

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.models.catalog import ModelEntry, list_models
from pitchside_ads.models.predictor import PREDICTORS
from pitchside_api.schemas import BackendInfo, ModelInfo

EXPORT_BACKENDS = (("onnx", "onnx"), ("tensorrt", "tensorrt"))  # （导出格式，运行它的预测器）
THRESHOLD_HINT = "先在验证集上评估并选阈值：pitchside eval run <模型> --part val，再 pitchside eval errors <评估> --apply-thresholds"


def missing_thresholds(entry: ModelEntry) -> list[str]:
    """模型说明里没有推理阈值的类别。"""
    return [c for c in entry.card.classes if c not in entry.card.thresholds]


def backend_options(entry: ModelEntry) -> list[BackendInfo]:
    """这个模型在这台服务器上的后端：能不能用，不能用时怎么办。"""
    names = [entry.card.predictor] if entry.card.predictor else []
    formats = {record["format"] for record in entry.card.exports}
    names += [p for fmt, p in EXPORT_BACKENDS if fmt in formats and p not in names]
    options = []
    for name in names:
        if name not in PREDICTORS:
            options.append(
                BackendInfo(name=name, available=False, reason=f"没有名为 {name} 的预测器")
            )
            continue
        missing = PREDICTORS.missing(name)
        extra = PREDICTORS.entry(name).meta.get("extra", "")
        how = f"：uv sync --package pitchside-api --extra {extra}" if extra else ""
        reason = f"需要安装 {'、'.join(missing)}{how}" if missing else None
        options.append(BackendInfo(name=name, available=not missing, reason=reason))
    return options


def class_display_names(dataset: str, cache: dict[str, dict[str, str]]) -> dict[str, str]:
    """类别的显示名：读数据集配置；配置不在（比如模型拷到了另一台电脑）时为空，界面上用类别名。"""
    name = dataset.partition("@")[0]
    if name not in cache:
        try:
            cache[name] = dict(load_dataset_config(name).display_names)
        except PitchsideError:
            cache[name] = {}
    return cache[name]


def unusable_reason(entry: ModelEntry, backends: list[BackendInfo]) -> str | None:
    """不能选为当前模型的原因；能选时为 None。"""
    missing = missing_thresholds(entry)
    if missing:
        return f"没有 {'、'.join(missing)} 的推理阈值。{THRESHOLD_HINT}"
    if not backends:
        return "模型说明里没有写用哪个预测器，也没有导出记录"
    if not any(b.available for b in backends):
        return "这台服务器上没有能运行它的后端：" + "；".join(
            f"{b.name} {b.reason}" for b in backends
        )
    return None


def model_infos(current: tuple[str, str] | None) -> list[ModelInfo]:
    """全部模型，新的在前。current 是当前模型的（引用，后端）。"""
    names_cache: dict[str, dict[str, str]] = {}
    infos = []
    for entry in list_models():
        card = entry.card
        backends = backend_options(entry)
        reason = unusable_reason(entry, backends)
        infos.append(
            ModelInfo(
                ref=card.ref,
                display_name=card.display_name,
                aliases=list(card.aliases),
                dataset=card.dataset,
                created_at=card.created_at,
                metrics=dict(card.metrics),
                classes=list(card.classes),
                display_names=class_display_names(card.dataset, names_cache),
                thresholds=dict(card.thresholds),
                thresholds_ready=not missing_thresholds(entry),
                predictor=card.predictor,
                backends=backends,
                selectable=reason is None,
                reason=reason,
                is_current=current is not None and current[0] == card.ref,
                current_backend=current[1] if current and current[0] == card.ref else None,
            )
        )
    return infos

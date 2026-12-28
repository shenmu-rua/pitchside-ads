"""推理配置 configs/infer/<名称>.yaml（ADR 0029）。

    source:     {type: video, params: {path: …}}     帧源表里的名字和参数
    model:      helmet-prod                          模型的引用、别名或显示名
    backend:    onnx                                 预测器的名字；不写时用模型说明里的
    thresholds: {}                                   逐类覆盖模型说明里的阈值（一般不写）
    outputs:    [{type: video}, {type: json}]        可以同时启用好几个
    pipeline:   {threads: true, mode: offline, queue_size: 4}

阈值从模型说明的 thresholds 段读（D6 选出来、写进去的），代码里没有写死的阈值：
换一个模型，自动换一套阈值。模型说明里没有、配置里也没写，就报错，而不是悄悄用一个 0.5。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.paths import get_workspace, infer_config_path
from pitchside_ads.data.core.config import check_keys
from pitchside_ads.models.card import ModelCard

SECTIONS = ("source", "model", "backend", "thresholds", "outputs", "pipeline")
MODES = ("offline", "realtime")  # 离线：一帧不丢；实时：只看最新的画面


@dataclass(frozen=True)
class Part:
    """一个帧源或输出：注册表里的名字和参数。"""

    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineSpec:
    """流水线参数。

    Attributes:
        threads: 用多线程流水线；False 是最朴素的串行循环。
        mode: offline（队列满了就等，一帧不丢）或 realtime（队列满了丢最旧的帧）。
        queue_size: 每个队列最多放几帧。
    """

    threads: bool = False
    mode: str = "offline"
    queue_size: int = 4


@dataclass(frozen=True)
class InferConfig:
    """一份推理配置。"""

    name: str
    source: Part
    model: str
    backend: str = ""
    thresholds: dict[str, float] = field(default_factory=dict)
    outputs: tuple[Part, ...] = ()
    pipeline: PipelineSpec = PipelineSpec()
    where: str = ""

    def to_dict(self) -> dict[str, Any]:
        """写进运行目录 config.yaml 的形式。"""
        return {
            "source": {"type": self.source.type, "params": self.source.params},
            "model": self.model,
            "backend": self.backend,
            "thresholds": self.thresholds,
            "outputs": [{"type": o.type, "params": o.params} for o in self.outputs],
            "pipeline": {
                "threads": self.pipeline.threads,
                "mode": self.pipeline.mode,
                "queue_size": self.pipeline.queue_size,
            },
        }


def _part(value: Any, where: str, what: str) -> Part:
    if isinstance(value, str):  # 简写：只写名字
        return Part(value)
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise ConfigError(
            f"{where} › {what}：应当写成 {{type: 名字, params: {{…}}}}",
            hint="例如 {type: video, params: {path: …}}",
        )
    check_keys(value, ("type", "params"), where, f"{what}.")
    params = value.get("params") or {}
    if not isinstance(params, dict):
        raise ConfigError(
            f"{where} › {what}.params：应当是“参数名: 值”的映射",
            hint="例如 {path: data/videos/a.mp4}",
        )
    return Part(value["type"], dict(params))


def parse_infer_config(data: Any, *, name: str, where: str) -> InferConfig:
    """校验推理配置。帧源、输出、后端的名字和参数，由各自的注册表在运行前检查。

    Raises:
        ConfigError: 段名写错（提示相近的名字）、缺少 source 或 model、类型不对。
    """
    if not isinstance(data, dict):
        raise ConfigError(
            f"{where}：推理配置应当是一组字段", hint=f"写 {'、'.join(SECTIONS)} 这几段"
        )
    check_keys(data, SECTIONS, where, "")
    for required in ("source", "model"):
        if required not in data:
            raise ConfigError(
                f"{where}：缺少 {required}", hint="参考 docs/requirements/D8-infer.md 第 6 节的写法"
            )
    outputs = data.get("outputs") or []
    if not isinstance(outputs, list):
        raise ConfigError(
            f"{where} › outputs：应当是一个列表", hint="例如 [{type: video}, {type: json}]"
        )
    thresholds = data.get("thresholds") or {}
    if not isinstance(thresholds, dict) or not all(
        isinstance(v, int | float) and 0 <= v <= 1 for v in thresholds.values()
    ):
        raise ConfigError(
            f"{where} › thresholds：应当是“类别: 0～1 之间的数”",
            hint="一般不写，阈值从模型说明里读",
        )
    pipeline = data.get("pipeline") or {}
    if not isinstance(pipeline, dict):
        raise ConfigError(
            f"{where} › pipeline：应当是一组字段",
            hint="例如 {threads: true, mode: offline, queue_size: 4}",
        )
    check_keys(pipeline, ("threads", "mode", "queue_size"), where, "pipeline.")
    spec = PipelineSpec(**pipeline)
    if spec.mode not in MODES:
        raise ConfigError(
            f"{where} › pipeline.mode：不认识“{spec.mode}”", hint=f"只能是 {'、'.join(MODES)}"
        )
    if not isinstance(spec.queue_size, int) or spec.queue_size < 1:
        raise ConfigError(
            f"{where} › pipeline.queue_size：队列必须有上限，应当是正整数", hint="一般写 2～8"
        )
    return InferConfig(
        name=name,
        source=_part(data["source"], where, "source"),
        model=str(data["model"]),
        backend=str(data.get("backend") or ""),
        thresholds={str(k): float(v) for k, v in thresholds.items()},
        outputs=tuple(_part(o, where, f"outputs[{i}]") for i, o in enumerate(outputs)),
        pipeline=spec,
        where=where,
    )


def load_infer_config(name: str) -> InferConfig:
    """读取 configs/infer/<name>.yaml。

    Raises:
        ConfigError: 配置不存在（列出已有的），或者内容不合法。
    """
    path = infer_config_path(name)
    where = path.relative_to(get_workspace()).as_posix()
    if not path.is_file():
        found = sorted(p.stem for p in path.parent.glob("*.yaml")) if path.parent.is_dir() else []
        hint = (
            f"已有的推理配置：{'、'.join(found)}"
            if found
            else f"在 configs/infer/ 下新建 {name}.yaml"
        )
        raise ConfigError(f"找不到推理配置 {where}", hint=hint)
    return parse_infer_config(read_yaml(path), name=name, where=where)


def resolve_thresholds(card: ModelCard, overrides: dict[str, float]) -> dict[str, float]:
    """每个类别的推理阈值：模型说明里的，再用配置逐类覆盖。

    Raises:
        ConfigError: 有类别既不在模型说明里、也不在配置里；或者配置里写了模型没有的类别。
    """
    unknown = sorted(set(overrides) - set(card.classes))
    if unknown:
        raise ConfigError(
            f"推理配置的 thresholds 里有模型没有的类别：{'、'.join(unknown)}",
            hint=f"模型的类别是 {'、'.join(card.classes)}",
        )
    merged = {**card.thresholds, **overrides}
    missing = [c for c in card.classes if c not in merged]
    if missing:
        raise ConfigError(
            f"模型 {card.ref} 没有类别 {'、'.join(missing)} 的推理阈值",
            hint="先在验证集上评估并选阈值：pitchside eval errors <评估> --apply-thresholds；或者在推理配置的 thresholds 里写明",
        )
    return {c: merged[c] for c in card.classes}

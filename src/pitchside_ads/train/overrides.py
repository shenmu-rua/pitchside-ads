"""三层参数合并与覆盖记录（ADR 0020）。

参数有三个来源，优先级从低到高：训练框架的默认值 → 配方 → 命令行的 --set 键=值。合并之后得到实际生效的
完整配置；每一处“上一层的值被下一层改掉了”都记成一条覆盖项：键、原值、新值、来源。三个月后再看，
就知道最终用的是什么、哪些值是谁改的。

--set 的值按 YAML 的规则解析：3 是整数，0.5 是小数，true 是布尔值，[1, 2] 是列表，其余是文字。
"""

from __future__ import annotations

import copy
import difflib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import yaml

from pitchside_ads.common.errors import ConfigError

SECTIONS = ("dataset", "trainer", "framework", "tracking")  # 能用 --set 覆盖的段（与配方相同）
RECIPE, CLI = "配方", "--set"  # 覆盖项的两种来源


@dataclass(frozen=True)
class Override:
    """一条覆盖项：key 从 old 改成了 new，是 source 改的。原来没有这个值时 old 为 None。"""

    key: str
    old: Any
    new: Any
    source: str

    def to_dict(self) -> dict[str, Any]:
        """写进 run.json 的形式。"""
        return {"key": self.key, "from": self.old, "to": self.new, "source": self.source}


def parse_set(text: str) -> tuple[str, Any]:
    """解析一个 --set：“framework.epochs=3” → ("framework.epochs", 3)。

    Raises:
        ConfigError: 没有等号，或者键为空。
    """
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"--set {text}：应当写成 键=值", hint="例如 --set framework.epochs=3")
    return key.strip(), yaml.safe_load(raw) if raw.strip() else ""  # 只解析一个值，不读文件


def apply_set(config: dict[str, Any], key: str, value: Any, source: str = CLI) -> Override:
    """把 config 里点号分隔的 key 改成 value（中间缺的层自动补上），返回覆盖项。

    Raises:
        ConfigError: 第一段不是配方的四段之一（提示相近的名字），或者路径中间的值不是映射。
    """
    parts = key.split(".")
    if parts[0] not in SECTIONS:
        close = difflib.get_close_matches(parts[0], SECTIONS, n=1, cutoff=0.6)
        guess = f"是不是想写 {close[0]}？" if close else ""
        raise ConfigError(
            f"--set {key}：配方里没有“{parts[0]}”段",
            hint=f"{guess}可以覆盖的段：{'、'.join(SECTIONS)}",
        )
    node = config
    for i, part in enumerate(parts[:-1]):
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(
                f"--set {key}：{'.'.join(parts[: i + 1])} 不是一组字段，不能再往下写",
                hint="检查键的写法",
            )
        node = child
    old = node.get(parts[-1])
    node[parts[-1]] = value
    return Override(key, copy.deepcopy(old), value, source)


def merge(
    defaults: Mapping[str, Any], recipe: Mapping[str, Any], sets: list[str]
) -> tuple[dict[str, Any], list[Override]]:
    """三层合并：框架默认值 → 配方 → --set，返回（实际生效的完整配置，覆盖项）。

    Args:
        defaults: 训练框架的默认参数（只用于 framework 段）。
        recipe: 配方的四段结构（Recipe.to_dict()）。
        sets: 命令行的 --set，按出现的顺序依次生效。

    Raises:
        ConfigError: 某个 --set 写错。
    """
    config = copy.deepcopy(dict(recipe))
    framework = dict(recipe.get("framework", {}))
    config["framework"] = {**copy.deepcopy(dict(defaults)), **framework}
    overrides = [
        Override(f"framework.{k}", copy.deepcopy(defaults.get(k)), v, RECIPE)
        for k, v in framework.items()
        if k not in defaults or defaults[k] != v
    ]
    for text in sets:
        overrides.append(apply_set(config, *parse_set(text)))
    return config, overrides

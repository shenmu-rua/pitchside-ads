"""group 划分：同一组的样本分进同一份。

工地视频抽帧时，相邻两帧几乎一模一样。如果一帧在训练集、下一帧在测试集，等于把答案泄漏给了模型。
所以按组划分：同一段视频、同一台相机或同一个工地的样本，作为一个整体决定去向。组的去向用组名的稳定数值决定，
和 hash 划分一样，新增数据不会改变已有组的去向。

组名怎么来：默认取上一级目录（"site01/cam1_0001.jpg" 的组名是 "site01"）；
也可以写正则表达式，第一个括号里的内容就是组名，例如 ``^(site\\d+/cam\\d+)_`` 按相机分组；
Roboflow 导出的数据写 roboflow：同一张原图的几个增强版本是一组。
"""

from __future__ import annotations

import re
from typing import Literal

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.core.origin import original_name
from pitchside_ads.data.split.ratios import check_ratios, part_of, unit
from pitchside_ads.data.split.registry import SPLITTERS


def freeze_key(params):
    return _group_key(params["group_by"], params["pattern"])


@SPLITTERS.register(
    "group", freeze_key=freeze_key, description="同一组的样本分进同一份：防止相邻帧泄漏"
)
def split_group(
    samples: list[Sample],
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    group_by: Literal["parent_dir", "regex", "roboflow"] = "parent_dir",
    pattern: str = "",
    salt: str = "",
) -> dict[str, str]:
    """按组划分。比例按组数近似：组越少，实际比例离设定的比例可能越远。

    Args:
        samples: 要划分的样本。
        ratios: 训练、验证、测试的比例。
        group_by: "parent_dir" 按上一级目录分组；"regex" 用 pattern 取组名；
            "roboflow" 按原图分组，文件名里没有 .rf. 的图自己是一组。
        pattern: group_by 为 regex 时的正则表达式，第一个括号里的内容是组名。
        salt: 加进哈希的一段文字。

    Returns:
        样本身份 → "train" / "val" / "test"。

    Raises:
        ConfigError: 比例不合法；group_by 为 regex 却没写 pattern、正则写错、有样本匹配不上。
    """
    check_ratios(ratios)
    key = _group_key(group_by, pattern)
    return {s.id: part_of(unit(key(s.id), salt), ratios) for s in samples}


def _group_key(group_by: str, pattern: str):
    """返回一个函数：样本身份 → 组名。"""
    if group_by == "parent_dir":
        return lambda sample_id: sample_id.rsplit("/", 1)[0] if "/" in sample_id else ""
    if group_by == "roboflow":
        return lambda sample_id: original_name(sample_id) or sample_id
    if not pattern:
        raise ConfigError(
            "group 划分的 group_by 为 regex 时必须写 pattern",
            hint=r"例如 pattern: '^(site\d+/cam\d+)_'，第一个括号里的内容是组名",
        )
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ConfigError(f"group 划分的 pattern 写错了：{exc}", hint="检查括号和转义") from None

    def key(sample_id: str) -> str:
        match = regex.search(sample_id)
        if match is None:
            raise ConfigError(
                f"样本 {sample_id} 匹配不上 group 划分的 pattern：{pattern}",
                hint="每个样本都要能取出组名",
            )
        return match.group(1) if regex.groups else match.group(0)

    return key

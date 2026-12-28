"""清洗（ADR 0018）：按配置的 clean 段执行检查项提出的建议动作，得到一份新的样本列表。

检查项只提出建议，清洗统一动手；动的只是内存里的统一表示，原始数据永远不动。清洗的结果进入新的版本：
改了清洗规则，处理设置随之改变，会生成另一个版本，旧版本仍在，两者可以对比训练效果。

    clean:
      drop_sample: [unreadable, duplicate]   # 丢弃整个样本
      drop_object: [degenerate]              # 丢弃那个目标
      clip_box: [out_of_bounds]              # 把框裁剪到图内
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Box, Sample
from pitchside_ads.data.validate.registry import all_codes
from pitchside_ads.data.validate.report import Issue


@dataclass(frozen=True)
class CleanResult:
    """清洗的结果。

    Attributes:
        samples: 清洗后的样本。
        applied: 执行了建议动作的问题。
    """

    samples: list[Sample]
    applied: list[Issue]


def check_policy(clean: Mapping[str, tuple[str, ...]], *, where: str) -> None:
    """核对 clean 段里写的问题代码：必须是某个检查项声明过的。写错时提示相近的代码。

    Raises:
        ConfigError: 问题代码不认识。
    """
    import difflib

    known = sorted(all_codes())
    for action, codes in clean.items():
        for code in codes:
            if code not in known:
                close = difflib.get_close_matches(code, known, n=1, cutoff=0.6)
                guess = f"是不是想写 {close[0]}？" if close else ""
                raise ConfigError(
                    f"{where} › clean.{action}：没有问题代码“{code}”",
                    hint=f"{guess}可选的有：{'、'.join(known)}",
                )


def handles(clean: Mapping[str, tuple[str, ...]]) -> Callable[[Issue], bool]:
    """返回一个判断：这个问题会不会被清洗处理掉（它的建议动作对它的问题代码启用了）。"""
    return lambda issue: bool(issue.action) and issue.code in clean.get(issue.action, ())


def apply_clean(
    samples: list[Sample], issues: list[Issue], clean: Mapping[str, tuple[str, ...]]
) -> CleanResult:
    """按 clean 段执行建议动作，返回新的样本列表（原来的样本对象不变，它们本来也改不了）。

    一个已标注的样本，如果全部目标都被清洗掉了，就改成“未标注”：它的标注已经不可信，
    不能当成“确认没有目标”的负样本。裁剪之后宽或高为 0 的框（整个在图外）直接丢弃。
    """
    should = handles(clean)
    applied = [i for i in issues if should(i)]
    drop_sample = {i.sample for i in applied if i.action == "drop_sample"}
    drop_object = {(i.sample, i.target) for i in applied if i.action == "drop_object"}
    clip_box = {(i.sample, i.target) for i in applied if i.action == "clip_box"}
    result = []
    for sample in samples:
        if sample.id in drop_sample:
            continue
        objects = []
        for n, obj in enumerate(sample.objects):
            if (sample.id, n) in drop_object:
                continue
            if (sample.id, n) in clip_box:
                obj = replace(obj, box=_clip(obj.box, sample.width, sample.height))
                if obj.box.width <= 0 or obj.box.height <= 0:
                    continue
            objects.append(obj)
        status = "unlabeled" if sample.objects and not objects else sample.status
        result.append(Sample(sample.id, sample.width, sample.height, status, tuple(objects)))
    return CleanResult(result, applied)


def _clip(box: Box, width: int, height: int) -> Box:
    """把框裁剪到图片范围之内。"""
    return Box(max(box.x1, 0), max(box.y1, 0), min(box.x2, width), min(box.y2, height))

"""划分服务：按数据集配置选用划分方法、校验参数，统计每一份的数量，该提醒的如实提醒（ADR 0015）。

样本不均衡时，划分只负责两件事：用分层等方法让各份的类别比例接近；如实写出每份每类的数量，小类过少时告警。
过采样、类别权重这些修正属于训练阶段，只作用于训练集；验证集和测试集永远保持真实分布。
限制背景图也是同样的道理：只去掉 train 里多出来的无目标图片，val、test 一张不动。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.data.core.config import DatasetConfig
from pitchside_ads.data.core.model import PARTS, Sample, Split
from pitchside_ads.data.core.origin import original_name, own_split, source_part
from pitchside_ads.data.split.ratios import unit
from pitchside_ads.data.split.registry import SPLITTERS

BACKGROUND_WARN = 0.5  # train 里无目标的图片超过这个比例、又没有设上限时提醒


@dataclass(frozen=True)
class SplitResult:
    """一次划分的结果。

    Attributes:
        split: 划分结果。
        counts: 每一份的数量：{份: {"images": 图片数, "objects": {类别: 目标数}}}。
        warnings: 写给人看的告警：没有沿用自带的划分、小类过少等。
        dropped: 为了限制背景图，从 train 里去掉的样本（身份）；它们不在 split 里。
    """

    split: Split
    counts: dict[str, dict[str, Any]]
    warnings: list[str]
    dropped: tuple[str, ...] = ()


def resolve_method(cfg: DatasetConfig) -> tuple[str, dict[str, Any]]:
    """取出配置里的划分方法，并按它的函数签名校验参数，返回（方法名，补齐默认值的参数）。

    Raises:
        NotRegisteredError: 没有这个划分方法（提示相近的名字）。
        ConfigError: 参数名不认识、类型不对等（错误信息带“文件 › split.params”）。
    """
    method = cfg.split.method
    return method, SPLITTERS.check_params(
        method, cfg.split.params, where=f"{cfg.where} › split.params"
    )


def split_samples(
    cfg: DatasetConfig, samples: list[Sample], *, frozen_test: set[str] | None = None
) -> SplitResult:
    """按配置划分样本，统计每一份的数量，给出小类告警。

    Args:
        cfg: 数据集配置。
        samples: 要划分的样本。
        frozen_test: 冻结的测试集（样本身份）。给出时，这些样本一律进测试集，其余样本一个都不进测试集。

    Raises:
        NotRegisteredError、ConfigError: 见 resolve_method；划分方法自己也可能报 ConfigError（比如比例不合法）。
    """
    method, params = resolve_method(cfg)
    assignment = SPLITTERS.get(method)(samples, **params)
    if frozen_test is not None:
        metadata = SPLITTERS.entry(method).meta
        if metadata.get("strict_test") and frozen_test != {
            k for k, v in assignment.items() if v == "test"
        }:
            raise ConfigError("冻结名单与本次划分的测试名单不一致，拒绝改变比赛、时间或场景边界")
        factory = metadata.get("freeze_key")
        assignment = freeze_test(
            assignment,
            frozen_test,
            params.get("ratios", (0.8, 0.1, 0.1)),
            key=factory(params) if factory else None,
        )
    dropped = extra_background(samples, assignment, cfg.split.max_background)
    for sample_id in dropped:
        del assignment[sample_id]
    plain = json.loads(canonical_json(params))  # 元组变成列表：和写进 split.json 再读回来的样子一致
    split = Split(method, plain, assignment)
    counts = count_parts(samples, split, cfg.classes)
    warnings = origin_warnings(samples, split)
    if cfg.split.max_background is None:
        warnings += background_warnings(samples, split)
    warnings += small_class_warnings(
        counts, cfg.classes, cfg.split.min_per_class, params.get("ratios")
    )
    return SplitResult(split, counts, warnings, dropped)


def extra_background(
    samples: list[Sample], assignment: dict[str, str], limit: float | None
) -> tuple[str, ...]:
    """train 里无目标的图片超过 limit 时，挑出多出来的那些；limit 为 None 时不限制。

    留哪些由样本身份的稳定数值决定：同样的数据每次留下同一批，和样本的先后顺序无关。
    """
    if limit is None:
        return ()
    train = [s for s in samples if assignment.get(s.id) == "train"]
    empty = sorted(
        (s.id for s in train if s.status == "no_objects"), key=lambda i: unit(i, "background")
    )
    others = len(train) - len(empty)
    allowed = int(others * limit / (1 - limit) + 1e-9)  # 加一点点：0.2 这类小数不能精确表示
    return tuple(sorted(empty[allowed:]))


def background_warnings(samples: list[Sample], split: Split) -> list[str]:
    """train 里大半是无目标的图片、又没有设上限时提醒：训练变慢，模型也容易倾向于什么都不报。"""
    train = [s for s in samples if split.assignment.get(s.id) == "train"]
    empty = sum(s.status == "no_objects" for s in train)
    if not train or empty / len(train) <= BACKGROUND_WARN:
        return []
    return [
        f"train 的 {len(train)} 张图里有 {empty} 张没有目标（{empty / len(train):.0%}）："
        "训练会变慢，也容易漏检。在 split 段写 max_background: 0.2 可以限制"
    ]


def count_parts(
    samples: list[Sample], split: Split, classes: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    """每一份的图片数和各类目标数。类别表里的类别都列出来（没有就是 0），表外的类别排在后面。"""
    counts: dict[str, dict[str, Any]] = {}
    for part in PARTS:
        members = [s for s in samples if split.assignment.get(s.id) == part]
        objects = Counter(o.cls for s in members for o in s.objects)
        ordered = list(classes) + sorted(set(objects) - set(classes))
        counts[part] = {"images": len(members), "objects": {c: objects[c] for c in ordered}}
    return counts


def origin_warnings(samples: list[Sample], split: Split) -> list[str]:
    """这次划分和数据原来的来历对不上时告警：自带的划分没有沿用；同一张原图的几个版本被拆开了。"""
    warnings = []
    own = own_split(s.id for s in samples)
    if own and split.method != "preset":
        held = "test" if "test" in own else "val"
        leaked = sum(
            part == "train" for i, part in split.assignment.items() if source_part(i) == held
        )
        sizes = "、".join(f"{part} {n} 张" for part, n in own.items())
        warnings.append(
            f"数据自带划分（{sizes}），这次没有沿用：原来 {held} 里的 {own.get(held, 0)} 张有 {leaked} 张进了 train。"
            "要沿用，在配置里写 split: {method: preset}"
        )
    versions: dict[str, set[str]] = defaultdict(set)
    for sample_id, part in split.assignment.items():
        name = original_name(sample_id)
        if name is not None:
            versions[name].add(part)
    torn = sum(len(parts) > 1 for parts in versions.values())
    if torn:
        warnings.append(
            f"有 {torn} 张原图的几个增强版本被分进了不同的份（文件名里的 .rf.）：测试集里会有训练时见过的图。"
            "写 split: {method: group, params: {group_by: roboflow}}，或者沿用自带的划分"
        )
    return warnings


def small_class_warnings(
    counts: dict[str, dict[str, Any]],
    classes: tuple[str, ...],
    least: int,
    ratios: tuple[float, float, float] | None = None,
) -> list[str]:
    """某一份一张图都没有、或者某一份里某类目标少于 least 个时告警。比例为 0 的份不检查。

    “一张图都没有”最常见于 group 划分：组太少时，三份的比例非常粗，几个组可能全部落进同一份。
    """
    warnings = []
    for i, part in enumerate(PARTS):
        if ratios is not None and ratios[i] == 0:
            continue
        if counts[part]["images"] == 0:
            warnings.append(f"{part} 一张图都没有：组或样本太少时会这样，检查划分方法和参数")
            continue
        for cls in classes:
            n = counts[part]["objects"].get(cls, 0)
            if n < least:
                warnings.append(f"{part} 里 {cls} 只有 {n} 个目标（少于 {least}）")
    return warnings


def freeze_test(
    assignment: dict[str, str],
    frozen: set[str],
    ratios: tuple[float, float, float],
    *,
    key: Callable[[str], str] | None = None,
) -> dict[str, str]:
    """冻结测试集：frozen 里的样本一律进测试集；划分方法分进测试集的其他样本，按训练、验证的比例改分。

    已经拿来比较结果的测试集不能变，否则新旧结果没法比。改分用样本身份的稳定数值决定，结果同样稳定。
    """
    if key:
        if frozen - assignment.keys():
            raise ConfigError("冻结的测试组存在缺失样本，请核对源数据或重新划分")
        locked = {key(name) for name in frozen}
        if any(key(name) in locked and name not in frozen for name in assignment):
            raise ConfigError(
                "冻结的测试组出现新增样本，继续划分会导致同组泄漏，请隔离新增样本或重新划分"
            )
    train_share = ratios[0] / (ratios[0] + ratios[1])
    result = {}
    for sample_id, part in assignment.items():
        if sample_id in frozen:
            result[sample_id] = "test"
        elif part == "test":
            result[sample_id] = (
                "train"
                if unit(key(sample_id) if key else sample_id, "freeze") < train_share
                else "val"
            )
        else:
            result[sample_id] = part
    return result

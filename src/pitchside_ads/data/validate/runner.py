"""执行器：按配置挑选检查项，先轻后重，聚合执行（ADR 0018）。

- 先轻后重：轻检查只看样本清单，几万个样本一两秒；重检查要逐个读图片。先跑全部轻检查，
  如果已经发现了清洗规则处理不了的错误（这些错误反正会拦下这次处理），就不再浪费时间跑重检查。
- 聚合执行：每个检查项都执行，一项出错（创建失败、检查时抛异常）只把它记为“出错”，其余照常，
  最后一次报出全部问题。
- 同一层的检查项共用一次遍历：快照逐个产出样本，每个样本依次交给这一层的全部检查项；
  重检查共用一份 ImageData，每张图最多读一次。
- 声明了 cacheable 的重检查，结论按“检查项、参数、文件内容哈希”缓存：文件没变就不再检查。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from pitchside_ads.common.fingerprint import HashCache, fingerprint_of
from pitchside_ads.data.core.config import DatasetConfig
from pitchside_ads.data.validate.cache import ConclusionCache
from pitchside_ads.data.validate.registry import CHECKS, Context, Exported, ImageData, meta
from pitchside_ads.data.validate.report import Issue, Report
from pitchside_ads.data.validate.snapshot import Snapshot


def run_pre(
    snapshot: Snapshot,
    cfg: DatasetConfig,
    *,
    light_only: bool = False,
    handled: Callable[[Issue], bool] | None = None,
    cache: HashCache | None = None,
    conclusions: ConclusionCache | None = None,
) -> Report:
    """前置质检：在划分之前检查样本。

    Args:
        snapshot: 要检查的快照。
        cfg: 数据集配置（类别表、checks 段）。
        light_only: 只执行轻检查。
        handled: 判断一个问题会不会被清洗处理掉；用来决定轻检查之后还要不要执行重检查。
            不给时，任何错误都算处理不了。
        cache: 文件哈希缓存，交给重检查使用。
        conclusions: 检查结论缓存；给出时，声明了 cacheable 的重检查复用上次的结论。

    Raises:
        ConfigError: checks 段里的名字、参数写错，或者停用却没写原因。
    """
    selection = CHECKS.select(cfg.checks, where=f"{cfg.where} › checks")
    report = Report(snapshot.fingerprint, skipped=dict(selection.skipped))
    # 导入失败的检查项也要报出来
    report.failed.update({f"模块 {m}": e for m, e in CHECKS.broken.items()})
    ctx = Context(cfg.classes, snapshot, cache)
    pre = [(n, p) for n, p in selection.chosen if meta(n)["gate"] in ("pre", "both")]
    light = [(n, p) for n, p in pre if meta(n)["cost"] == "light"]
    heavy = [(n, p) for n, p in pre if meta(n)["cost"] == "heavy"]

    _run_tier(light, snapshot, ctx, report)
    unhandled = [i for i in report.errors() if handled is None or not handled(i)]
    if light_only:
        report.stopped = "只执行了轻检查（--light）"
    elif heavy and unhandled:
        report.stopped = f"轻检查发现了 {len(unhandled)} 个清洗规则处理不了的错误，没有执行重检查"
    else:
        _run_tier(heavy, snapshot, ctx, report, with_image=True, conclusions=conclusions)
    return report


def run_post(
    exported: Exported, snapshot: Snapshot, cfg: DatasetConfig, *, cache: HashCache | None = None
) -> Report:
    """后置质检：导出之后检查划分与产物。每个检查项只调用一次 inspect，同样聚合执行。

    Raises:
        ConfigError: checks 段里的名字、参数写错，或者停用却没写原因。
    """
    selection = CHECKS.select(cfg.checks, where=f"{cfg.where} › checks")
    report = Report(snapshot.fingerprint, skipped=dict(selection.skipped))
    ctx = Context(cfg.classes, snapshot, cache)
    for name, params in selection.chosen:
        if meta(name)["gate"] not in ("post", "both"):
            continue
        outcome = CHECKS.call(name, CHECKS.get(name), **params)
        if not outcome.ok:
            report.failed[name] = outcome.error
            continue
        _collect(name, outcome.value.inspect, (exported, ctx), {name: outcome.value}, report)
    return report


def _run_tier(
    chosen: list[tuple[str, dict[str, Any]]],
    snapshot: Snapshot,
    ctx: Context,
    report: Report,
    *,
    with_image: bool = False,
    conclusions: ConclusionCache | None = None,
) -> None:
    """执行一层检查项：先创建它们，再遍历一次快照，每个样本交给全部检查项，最后调用各自的 finish。

    with_image 为 True（重检查）时，每个样本准备一份 ImageData，这一层的检查项共用它。
    给出 conclusions 时，声明了 cacheable 的检查项先查结论缓存。
    """
    active = {}
    for name, params in chosen:
        outcome = CHECKS.call(name, CHECKS.get(name), **params)
        if outcome.ok:
            active[name] = outcome.value
        else:
            report.failed[name] = outcome.error
    if not active:
        return
    params = dict(chosen)
    for sample in snapshot.iter_samples():
        image = ImageData(snapshot.image_path(sample), ctx.cache) if with_image else None
        args = (sample, ctx, image) if with_image else (sample, ctx)
        for name, instance in list(active.items()):
            if image is not None and conclusions is not None and meta(name).get("cacheable"):
                _cached(
                    name, instance, sample, ctx, image, params[name], conclusions, active, report
                )
            else:
                _collect(name, instance.visit, args, active, report)
    for name, instance in list(active.items()):
        if hasattr(instance, "finish"):
            _collect(name, instance.finish, (ctx,), active, report)


def _collect(
    name: str, method: Callable[..., Iterable[Issue]], args: tuple, active: dict, report: Report
) -> None:
    """按聚合执行调用检查项的一个方法：正常时收下问题；出错时记为“出错”，这一项不再继续。"""
    outcome = CHECKS.call(name, lambda: list(method(*args)))
    if outcome.ok:
        report.issues.extend(outcome.value)
    else:
        report.failed[name] = outcome.error
        active.pop(name, None)


def _cached(name, instance, sample, ctx, image, params, conclusions, active, report) -> None:
    """先查结论缓存：同一个检查项、同样的参数、同样内容的文件，直接复用上次的结论。"""
    key = fingerprint_of({"check": name, "params": params, "file": image.hash()})
    stored = conclusions.get(key)
    if stored is not None:  # 结论里不存样本身份：内容相同的另一个文件也能用，取出时填上当前的样本
        report.issues.extend(Issue.from_dict({**i, "sample": sample.id}) for i in stored)
        return
    before = len(report.issues)
    _collect(name, instance.visit, (sample, ctx, image), active, report)
    if name in active:  # 检查项自身出错时不缓存
        fresh = [i.to_dict() for i in report.issues[before:]]
        conclusions.put(key, [{k: v for k, v in i.items() if k != "sample"} for i in fresh])

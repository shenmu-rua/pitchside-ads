"""编排：pitchside data prepare 把读取、质检、清洗、划分、导出、生成版本串成一条流程（ADR 0017、0018）。

功能子包（convert、split、validate）互不依赖，各自可测；把它们串起来的逻辑集中在这里。它依赖各个功能子包，
没有任何子包依赖它，只有命令行调用它。D4 把两道质检关口插进流程时，只改了这一个文件。

    算原始指纹和处理指纹 → 版本已存在且核对通过：直接复用
    → 否则：读取 → 前置质检 → 清洗 → 划分 → 导出 → 后置质检 → 生成版本

有清洗处理不了的错误（或者有检查项自身出错）时，不生成版本；质检报告写进这次运行的目录。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import HashCache, canonical_json, hash_file, short_id
from pitchside_ads.common.paths import cache_file
from pitchside_ads.common.run import Run
from pitchside_ads.data.convert.export import DATA_YAML, TRAIN_FORMAT, export_training
from pitchside_ads.data.convert.service import read_source, source_dir
from pitchside_ads.data.core.config import DatasetConfig
from pitchside_ads.data.core.fingerprints import processed_fingerprint, raw_fingerprint
from pitchside_ads.data.core.version import (
    DatasetVersion,
    VersionNotFoundError,
    find_version,
    load_version,
    verify_version,
    write_version,
)
from pitchside_ads.data.split.registry import SPLITTERS
from pitchside_ads.data.split.service import resolve_method, split_samples
from pitchside_ads.data.validate.cache import ConclusionCache
from pitchside_ads.data.validate.clean import apply_clean, check_policy, handles
from pitchside_ads.data.validate.registry import CHECKS, Exported
from pitchside_ads.data.validate.report import Report
from pitchside_ads.data.validate.runner import run_post, run_pre
from pitchside_ads.data.validate.snapshot import take_snapshot

HASH_CACHE = "hashes.sqlite"  # 文件哈希缓存放在 cache/ 下的这个文件里
CONCLUSIONS = "checks.sqlite"  # 检查结论缓存
REPORT = "report.json"  # 质检报告，写在这次运行的目录里

# 处理逻辑的版本号：读取、质检、清洗、划分、导出的行为变了（结果会不同）就加一，旧版本才不会被误当成可以复用。
# D4 插入了质检与清洗，所以从 1 升到 2。
PIPELINE_VERSION = 3


class PrepareError(PitchsideError):
    """准备数据集版本时遇到的问题，例如同名的版本已经存在却核对不通过。"""


class QualityError(PitchsideError):
    """质检发现了清洗处理不了的错误，不生成版本。

    Attributes:
        report: 质检报告，命令行据此列出问题。
    """

    def __init__(self, message: str, *, hint: str, report: Report) -> None:
        super().__init__(message, hint=hint)
        self.report = report


@dataclass(frozen=True)
class PrepareResult:
    """一次 prepare 的结果。

    Attributes:
        version: 生成或复用的版本。
        created: 是否新生成；复用已有版本时为 False。
        report: 这次的质检报告；复用已有版本时为 None（没有重新检查）。
    """

    version: DatasetVersion
    created: bool
    report: Report | None = None


def settings_of(cfg: DatasetConfig) -> dict[str, Any]:
    """影响处理结果的全部设置，它们和原始指纹一起决定处理指纹。

    划分参数、检查项参数先按函数签名补齐默认值：写不写默认值，结果都一样，处理指纹也就一样。冻结测试集写的
    版本编号换成完整的编号，同样的道理。检查项的启停和清洗规则会改变结果，都算在内。显示名、原始数据放在哪个
    目录不影响结果，不算在内（目录换了而内容没变，原始指纹不变）。

    Raises:
        NotRegisteredError、ConfigError: 划分方法、检查项或清洗规则写错。
        VersionNotFoundError: 冻结测试集指定的版本不存在。
    """
    method, params = resolve_method(cfg)
    frozen = (
        find_version(cfg.name, cfg.split.freeze_from).version if cfg.split.freeze_from else None
    )
    split: dict[str, Any] = {
        "method": method,
        "params": params,
        "min_per_class": cfg.split.min_per_class,
    }
    if frozen:  # 只在冻结时写进去：不冻结的配置，处理指纹不受影响
        split["freeze_from"] = frozen
    selection = CHECKS.select(cfg.checks, where=f"{cfg.where} › checks")
    check_policy(cfg.clean, where=cfg.where)
    settings = {
        "source": {"format": cfg.source.format, "missing_label": cfg.source.missing_label},
        "classes": list(cfg.classes),
        "task": cfg.task,
        "split": split,
        "checks": {"chosen": dict(selection.chosen), "skipped": sorted(selection.skipped)},
        "clean": {action: sorted(codes) for action, codes in sorted(cfg.clean.items())},
        "export": {"format": TRAIN_FORMAT},
    }
    # 这两项只在写了的时候才放进去：没写的配置，处理指纹不受影响
    if cfg.ignored:
        settings["ignored"] = list(cfg.ignored)
    if cfg.split.max_background is not None:
        split["max_background"] = cfg.split.max_background
    # 元组变成列表：和写进 dataset.json 再读回来的样子一致
    return json.loads(canonical_json(settings))


def prepare(cfg: DatasetConfig, *, run: Run) -> PrepareResult:
    """准备数据集版本：输入和设置没变时复用，否则经过两道质检关口生成新版本。

    Args:
        cfg: 数据集配置。
        run: 当前的运行。原始指纹记为它的输入，质检报告写进它的目录，新版本的 created_by 指向它。

    Raises:
        NotRegisteredError、ConfigError: 配置写错（在读取任何数据之前就会发现）。
        PrepareError: 同名的版本已经存在，却核对不通过。
        QualityError: 质检发现了清洗处理不了的错误，或者有检查项自身出错。
        AnnotationError、ImageReadError: 原始数据读不出来。
    """
    settings = settings_of(cfg)  # 先校验配置：写错了不必白算一遍指纹
    with (
        HashCache(cache_file(HASH_CACHE)) as cache,
        ConclusionCache(cache_file(CONCLUSIONS)) as conclusions,
    ):
        raw = raw_fingerprint(source_dir(cfg), cache)  # 没变的文件不再读
        processed = processed_fingerprint(raw, settings, PIPELINE_VERSION)
        run.add_input("raw", raw)
        existing = _reusable(cfg, processed)
        if existing is not None:
            return PrepareResult(existing, created=False)

        source = read_source(cfg)
        policy = cfg.clean
        before = take_snapshot(source.samples, source.images, run.path("snapshot"), raw)
        pre = run_pre(before, cfg, handled=handles(policy), cache=cache, conclusions=conclusions)
        _stop_if_bad(pre, [i for i in pre.errors() if not handles(policy)(i)], "前置", run)
        cleaned = apply_clean(source.samples, pre.issues, policy)

        frozen = settings["split"].get("freeze_from")
        frozen_test = set(load_version(cfg.name, frozen).split().ids("test")) if frozen else None
        result = split_samples(cfg, cleaned.samples, frozen_test=frozen_test)
        # 为限制背景图去掉的样本不进版本：样本清单、划分、导出始终是同一批
        kept = [s for s in cleaned.samples if s.id in result.split.assignment]
        after = take_snapshot(kept, source.images, run.path("snapshot-clean"), raw)
        info: dict[str, Any] = {
            "settings": settings,
            "split": {
                "method": result.split.method,
                "params": result.split.params,
                "frozen_from": frozen,
                "dropped_background": len(result.dropped),
            },
            "counts": result.counts,
            "warnings": result.warnings,
            "created_by": run.ref,
            "pipeline_version": PIPELINE_VERSION,
            "fingerprints": {"raw": raw},
            "export": {"format": TRAIN_FORMAT, "data_yaml": f"export/{TRAIN_FORMAT}/{DATA_YAML}"},
        }
        reports: list[Report] = []

        def build_export(out):
            """导出之后立刻做后置质检；有错误时抛出，write_version 会删掉临时目录，不留下半个版本。"""
            folder = out / TRAIN_FORMAT
            export_training(
                kept, result.split, folder, classes=cfg.classes, images=source.images, task=cfg.task
            )
            post = run_post(Exported(result.split, folder), after, cfg, cache=cache)
            report = pre.merge(post)
            reports.append(report)
            _stop_if_bad(report, post.errors(), "后置", run)
            # 回调在写 dataset.json 之前执行，质检摘要随来历一起写进去
            audit = {
                "before": {
                    "images": len(source.samples),
                    "objects": sum(len(s.objects) for s in source.samples),
                },
                "after": {"images": len(kept), "objects": sum(len(s.objects) for s in kept)},
                "actions": [issue.to_dict() for issue in cleaned.applied],
                "background_removed": len(result.dropped),
            }
            detail = {**report.to_dict(), "audit": audit}
            write_json(run.path(REPORT), detail)
            # 临时版本目录与导出目录同批发布，回收运行记录后仍能核对质检。
            write_json(out.parent / "quality.json", detail)
            info["fingerprints"]["quality"] = hash_file(out.parent / "quality.json")
            info["quality"] = _quality(
                report, cleaned.applied, len(source.samples) - len(cleaned.samples), run
            )

        version, created = write_version(
            cfg.name,
            processed,
            samples=kept,
            split=result.split,
            info=info,
            build_export=build_export,
        )
        return PrepareResult(version, created, reports[0] if reports else None)


def check_dataset(cfg: DatasetConfig, *, run: Run, light_only: bool = False) -> Report:
    """只做前置质检、不生成版本（pitchside data check）：改了配置或数据之后，先看看有什么问题。

    只跑轻检查时，不读任何图片的内容：不算原始指纹（快照指纹只包含样本清单），也不执行重检查。

    Raises:
        NotRegisteredError、ConfigError: 配置写错。
        QualityError: 有清洗处理不了的错误，或者有检查项自身出错。
    """
    CHECKS.select(cfg.checks, where=f"{cfg.where} › checks")  # 先校验配置
    check_policy(cfg.clean, where=cfg.where)
    with (
        HashCache(cache_file(HASH_CACHE)) as cache,
        ConclusionCache(cache_file(CONCLUSIONS)) as conclusions,
    ):
        raw = "" if light_only else raw_fingerprint(source_dir(cfg), cache)
        source = read_source(cfg)
        snapshot = take_snapshot(source.samples, source.images, run.path("snapshot"), raw)
        handled = handles(cfg.clean)
        report = run_pre(
            snapshot,
            cfg,
            light_only=light_only,
            handled=handled,
            cache=cache,
            conclusions=conclusions,
        )
    _stop_if_bad(report, [i for i in report.errors() if not handled(i)], "前置", run)
    return report


def reconcile_config(cfg: DatasetConfig) -> tuple[list[str], list[str]]:
    """配置与代码对账（pitchside registry check）：把数据集配置里所有对不上的地方一次列全。

    Returns:
        （问题，提示）。问题包括写错的检查项名、参数名、类型，停用没写原因，划分方法或参数写错，
        clean 段里不存在的问题代码；提示列出配置里没提到、按默认参数启用的检查项。
    """
    problems = CHECKS.reconcile(cfg.checks, where=f"{cfg.where} › checks")
    from pitchside_ads.data.convert.registry import READERS

    if cfg.source.format not in READERS:
        problems.append(f"未登记的读取器 {cfg.source.format}")
    try:
        SPLITTERS.check_params(
            cfg.split.method, cfg.split.params, where=f"{cfg.where} › split.params"
        )
    except PitchsideError as exc:
        problems.append(f"{exc.message}（{exc.hint}）")
    try:
        check_policy(cfg.clean, where=cfg.where)
    except PitchsideError as exc:
        problems.append(f"{exc.message}（{exc.hint}）")
    mentioned = set(cfg.checks or {})
    notes = [
        f"检查项 {n} 没有写在配置里，按默认参数启用"
        for n in CHECKS.names()
        if n not in mentioned and not CHECKS.entry(n).meta.get("opt_in")
    ]
    return problems, notes


def _reusable(cfg: DatasetConfig, processed: str) -> DatasetVersion | None:
    """同一个处理指纹的版本已经存在：核对通过就复用；核对不通过就报错。"""
    try:
        existing = load_version(cfg.name, short_id(processed))
    except VersionNotFoundError:
        return None
    problems = verify_version(existing)
    if problems:
        raise PrepareError(
            f"版本 {existing.version} 已经存在，但核对没有通过：{problems[0]}",
            hint=f"把 data/processed/{cfg.name}/{existing.version}/ 移走后重新执行",
        )
    return existing


def _stop_if_bad(report: Report, errors: list, gate: str, run: Run) -> None:
    """有处理不了的错误、或者有检查项自身出错：写下报告，不再继续。"""
    write_json(run.path(REPORT), report.to_dict())
    if errors or report.failed:
        problems = (
            f"{len(errors)} 个清洗处理不了的错误"
            if errors
            else f"{len(report.failed)} 个检查项自身出错"
        )
        how = "修正原始数据，或者在数据集配置的 clean 段里写明处理办法"
        if any(e.code == "missing_class" for e in errors):  # 清洗帮不上忙：类别太多、或者样本太少
            how = "只需要其中几类时，在数据集配置里写 detect；都需要时，补充少见类别的样本"
        raise QualityError(
            f"{gate}质检发现了 {problems}，没有生成版本",
            hint=f"报告：{run.ref}/{REPORT}。{how}",
            report=report,
        )


def _quality(report: Report, applied: list, dropped: int, run: Run) -> dict[str, Any]:
    """写进 dataset.json 的质检摘要：完整的报告在生成它的那次运行的目录里。"""
    return {
        "snapshot": report.snapshot,
        "summary": report.to_dict()["summary"],
        "cleaned": len(applied),
        "dropped_samples": dropped,
        "skipped": report.skipped,
        "report": f"{run.ref}/{REPORT}",
    }

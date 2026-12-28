"""pitchside data：管理数据集：配置初稿、格式转换（ADR 0013），准备数据集版本（ADR 0015～0017）。"""

import click

from pitchside_ads.cli.table import format_table
from pitchside_ads.common.fingerprint import HashCache
from pitchside_ads.common.paths import cache_file, get_workspace
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.service import convert_dataset, new_dataset_config, source_dir
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.data.core.version import (
    VersionCheckError,
    VersionNotFoundError,
    find_version,
    list_versions,
    verify_version,
)
from pitchside_ads.data.pipeline import HASH_CACHE, QualityError, check_dataset, prepare
from pitchside_ads.data.reports import generate_reports
from pitchside_ads.data.validate.clean import handles
from pitchside_ads.data.validate.report import ACTION_TEXT, SEVERITY_TEXT, Report

STATUS_TEXT = {"labeled": "已标注", "no_objects": "无目标", "unlabeled": "未标注"}


def _rel(path) -> str:
    """相对工作区的路径，输出时更短、换台电脑也看得懂。"""
    return path.relative_to(get_workspace()).as_posix()


@click.group("data")
def data_group() -> None:
    """管理数据集：生成配置、转换格式、准备数据集版本。"""


@data_group.command("new")
@click.argument("name", metavar="数据集")
@click.option(
    "--format",
    "fmt",
    required=True,
    metavar="格式",
    help="原始数据的格式，例如 voc、coco、yolo、labelme。",
)
@click.option(
    "--source",
    default=None,
    metavar="目录",
    help="原始数据目录，相对 data/raw/；不写时与数据集同名。",
)
def new_cmd(name: str, fmt: str, source: str | None) -> None:
    """为数据集生成一份配置初稿；已有的文件不覆盖。"""
    result = new_dataset_config(name, fmt, source=source)
    if not result.created:
        click.echo(f"配置已存在，没有改动：{_rel(result.path)}")
        return
    click.echo(f"已生成配置初稿：{_rel(result.path)}")
    if result.classes:
        click.echo(
            f"  从原始数据统计出 {len(result.classes)} 个类别：{'、'.join(result.classes)}（顺序就是编号，请确认）"
        )
    else:
        click.echo(
            f"  还没有统计出类别：把数据放进 data/raw/{source or name}/（里面怎么摆都可以），"
            "删掉这份初稿，再执行一次"
        )


@data_group.command("convert")
@click.argument("name", metavar="数据集")
@click.option(
    "--to", "target", required=True, metavar="格式", help="目标格式，例如 yolo、coco、voc。"
)
def convert_cmd(name: str, target: str) -> None:
    """把数据集读成统一表示，写出样本清单和目标格式。"""
    cfg = load_dataset_config(name)
    with start_run(
        "data", dataset=name, command=f"pitchside data convert {name} --to {target}"
    ) as run:
        result = convert_dataset(cfg, target)
        run.summary.update(
            action="convert",
            target=target,
            samples=result.samples,
            statuses=result.statuses,
            classes=result.classes,
        )
    statuses = "，".join(f"{STATUS_TEXT[k]} {v}" for k, v in result.statuses.items())
    objects = sum(result.classes.values())
    classes = "，".join(f"{k} {v}" for k, v in result.classes.items()) or "无"
    click.echo(f"已转换数据集 {name}：{result.source_format} → {result.target_format}")
    click.echo(f"  样本 {result.samples} 张：{statuses}")
    click.echo(f"  目标 {objects} 个：{classes}")
    click.echo(f"  样本清单：{_rel(result.manifest)}")
    click.echo(f"  输出目录：{_rel(result.output)}/")
    for note in result.notes:
        click.echo(f"注意：{note}")


@data_group.command("prepare")
@click.argument("name", metavar="数据集")
def prepare_cmd(name: str) -> None:
    """准备数据集版本：读取、划分、导出训练格式；输入和设置都没变时直接复用。"""
    cfg = load_dataset_config(name)
    with start_run("data", dataset=name, command=f"pitchside data prepare {name}") as run:
        try:
            result = prepare(cfg, run=run)
        except QualityError as exc:  # 先列出问题，再按统一的格式报错
            for line in issues_table(exc.report):
                click.echo(line)
            raise
        run.add_input("dataset", f"{name}@{result.version.version}")
        run.summary.update(action="prepare", version=result.version.version, created=result.created)
    info = result.version.info
    state = "新生成" if result.created else "复用已有版本，没有重新处理"
    click.echo(f"数据集 {name} 的版本：{result.version.version}（{state}）")
    ignored = info["settings"].get("ignored")
    if ignored:
        chosen = "、".join(info["settings"]["classes"])
        click.echo(f"  类别：只检测 {chosen}（另有 {len(ignored)} 类不检测）")
    click.echo(f"  划分：{info['split']['method']} {info['split']['params']}")
    if info["split"].get("frozen_from"):
        click.echo(f"  测试集：沿用版本 {info['split']['frozen_from']}（冻结）")
    if info["split"].get("dropped_background"):
        limit = info["settings"]["split"]["max_background"]
        dropped = info["split"]["dropped_background"]
        click.echo(f"  背景图：train 去掉了 {dropped} 张无目标的图片（上限 {limit:.0%}）")
    for line in counts_table(info["counts"]):
        click.echo(f"  {line}")
    click.echo(f"  data.yaml：{_rel(result.version.path / info['export']['data_yaml'])}")
    quality = info.get("quality")
    if quality:
        summary = quality["summary"]
        click.echo(
            f"  质检：{summary['error']} 个错误、{summary['warning']} 个警告；清洗了 {quality['cleaned']} 处，"
            f"丢弃了 {quality['dropped_samples']} 个样本；报告：{quality['report']}"
        )
    for warning in info["warnings"]:
        click.echo(f"注意：{warning}")


def counts_table(counts: dict) -> list[str]:
    """每一份的图片数和各类目标数，排成表格。"""
    classes = list(next(iter(counts.values()))["objects"]) if counts else []
    rows = [
        [part, str(c["images"]), *(str(c["objects"].get(k, 0)) for k in classes)]
        for part, c in counts.items()
    ]
    return format_table(["份", "图片", *classes], rows)


@data_group.command("list")
@click.argument("name", metavar="数据集")
def list_cmd(name: str) -> None:
    """列出数据集的全部版本，新的在前。"""
    versions = list_versions(name)
    if not versions:
        click.echo(f"数据集 {name} 还没有版本：执行 pitchside data prepare {name} 生成")
        return
    rows = []
    for v in versions:
        counts = v.info.get("counts", {})
        rows.append(
            [
                v.version,
                v.info.get("created_at", "")[:19].replace("T", " "),
                v.info.get("split", {}).get("method", ""),
                *(str(counts.get(p, {}).get("images", 0)) for p in ("train", "val", "test")),
                v.info.get("created_by", ""),
            ]
        )
    for line in format_table(
        ["版本", "生成时间", "划分", "train", "val", "test", "生成它的运行"], rows
    ):
        click.echo(line)


@data_group.command("verify")
@click.argument("name", metavar="数据集")
@click.argument("version", required=False, metavar="[版本]")
@click.option("--deep", is_flag=True, help="逐个文件重算导出目录和原始数据的指纹（慢一些）。")
def verify_cmd(name: str, version: str | None, deep: bool) -> None:
    """核对一个版本有没有被改动过；不写版本时核对最新的一个。"""
    target = _target_version(name, version)
    _verify(name, target, deep)


def _target_version(name, version):
    if version is None:
        versions = list_versions(name)
        if not versions:
            raise VersionNotFoundError(
                f"数据集 {name} 还没有任何版本", hint=f"先执行 pitchside data prepare {name}"
            )
        return versions[0]
    return find_version(name, version)


@data_group.command("report")
@click.argument("name", metavar="数据集")
@click.argument("version", required=False, metavar="[版本]")
def report_cmd(name: str, version: str | None) -> None:
    """从已发布版本生成分布分析和质检处置报告，省略版本时使用最新版本。"""
    target = _target_version(name, version)
    with start_run(
        "report", dataset=name, command=f"pitchside data report {name} {target.version}"
    ) as run:
        generate_reports(target, run)
        click.echo(f"数据分布与质检报告：{_rel(run.dir)}")


def _verify(name, target, deep):
    raw = source_dir(load_dataset_config(name)) if deep else None
    with HashCache(cache_file(HASH_CACHE)) as cache:
        problems = verify_version(target, deep=deep, raw=raw, cache=cache)
    scope = "逐个文件" if deep else "样本清单与划分"
    if not problems:
        click.echo(f"核对数据集 {name} 的版本 {target.version}（{scope}）：没有发现问题")
        return
    for problem in problems:
        click.echo(f"  - {problem}")
    raise VersionCheckError(
        f"版本 {target.version} 核对没有通过，发现 {len(problems)} 个问题",
        hint=f"不要用这个版本训练；执行 pitchside data prepare {name} 生成新的版本",
    )


def issues_table(report: Report, limit: int = 20, handled=None) -> list[str]:
    """把质检报告里的问题排成表格（最多 limit 行），再加上跳过、出错的检查项和统计。

    给出 handled 时，清洗会执行的建议动作后面标上“（会执行）”。
    """
    order = ("error", "warning", "info")
    rows = []
    for i in sorted(report.issues, key=lambda i: order.index(i.severity))[:limit]:
        action = ACTION_TEXT[i.action] + (
            "（会执行）" if handled is not None and handled(i) else ""
        )
        rows.append([SEVERITY_TEXT[i.severity], i.check, i.sample or "—", i.message, action])
    lines = format_table(["级别", "检查项", "样本", "说明", "建议"], rows) if rows else []
    if len(report.issues) > limit:
        lines.append(f"……另有 {len(report.issues) - limit} 个问题，见报告")
    lines += [f"跳过 {name}：{reason}" for name, reason in report.skipped.items()]
    lines += [f"出错 {name}：{error}" for name, error in report.failed.items()]
    if report.stopped:
        lines.append(report.stopped)
    lines.append(report.summary())
    return lines


@data_group.command("check")
@click.argument("name", metavar="数据集")
@click.option(
    "--light", "light_only", is_flag=True, help="只执行轻检查：不读图片内容，几秒钟出结果。"
)
def check_cmd(name: str, light_only: bool) -> None:
    """前置质检：列出问题和建议动作，不生成版本。有清洗处理不了的错误时退出码为 1。"""
    cfg = load_dataset_config(name)
    command = f"pitchside data check {name}" + (" --light" if light_only else "")
    with start_run("data", dataset=name, command=command) as run:
        try:
            report = check_dataset(cfg, run=run, light_only=light_only)
        except QualityError as exc:
            for line in issues_table(exc.report, handled=handles(cfg.clean)):
                click.echo(line)
            raise
        run.summary.update(action="check", light=light_only, summary=report.to_dict()["summary"])
    for line in issues_table(report, handled=handles(cfg.clean)):
        click.echo(line)

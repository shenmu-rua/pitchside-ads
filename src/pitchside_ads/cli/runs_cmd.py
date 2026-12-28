"""pitchside runs：查看运行记录。"""

import json

import click

from pitchside_ads.cli.table import format_table
from pitchside_ads.common.errors import RunNotFoundError
from pitchside_ads.common.runs import LineageNode, find_run, latest_run, lineage, list_runs

STATUS_TEXT = {"running": "运行中", "succeeded": "成功", "failed": "失败", "interrupted": "已中断"}


def _time(info: dict) -> str:
    """2026-12-14T10:15:00+08:00 -> 2026-12-14 10:15:00"""
    return (info.get("started_at") or "")[:19].replace("T", " ")


def _duration(info: dict) -> str:
    seconds = info.get("duration_s")
    return "-" if seconds is None else f"{seconds:.2f} 秒"


@click.group("runs")
def runs() -> None:
    """查看运行记录。"""


@runs.command("list")
@click.option("--dataset", help="只看这个数据集的运行（不属于数据集的用 _workspace）。")
@click.option("--stage", help="只看这个阶段的运行。")
@click.option(
    "--status",
    type=click.Choice(["running", "succeeded", "failed", "interrupted"]),
    help="只看这个状态的运行。",
)
@click.option("--json", "as_json", is_flag=True, help="输出 JSON，便于脚本处理。")
def list_cmd(dataset: str | None, stage: str | None, status: str | None, as_json: bool) -> None:
    """列出运行，新的在前。"""
    items = list_runs(dataset=dataset, stage=stage, status=status)
    if as_json:
        click.echo(json.dumps(items, ensure_ascii=False, indent=2))
        return
    if not items:
        click.echo("还没有运行记录。")
        return
    header = ["运行引用", "状态", "开始时间", "耗时"]
    rows = [
        [i["ref"], STATUS_TEXT.get(i["status"], i["status"]), _time(i), _duration(i)] for i in items
    ]
    for line in format_table(header, rows):
        click.echo(line)


@runs.command("show")
@click.argument("key")
@click.option("--json", "as_json", is_flag=True, help="输出完整的 run.json。")
@click.option("--lineage", "with_lineage", is_flag=True, help="沿着输入一路追溯来源。")
def show_cmd(key: str, as_json: bool, with_lineage: bool) -> None:
    """查看一次运行的详情。KEY 可以是完整引用、运行编号或编号的前几位。"""
    if with_lineage:
        for line in _tree(lineage(key)):
            click.echo(line)
        return
    info = find_run(key)
    if as_json:
        click.echo(json.dumps(info, ensure_ascii=False, indent=2))
        return
    code = info.get("code") or {}
    dirty = {True: "，有未提交的改动", False: "，无未提交的改动"}.get(code.get("dirty"), "")
    env = info.get("env") or {}
    lines = [
        ("引用", info["ref"]),
        ("命令", info.get("command", "")),
        ("状态", STATUS_TEXT.get(info["status"], info["status"])),
        ("开始", _time(info)),
        ("耗时", _duration(info)),
        ("代码", f"{code.get('git_commit') or '未知'}{dirty}"),
        ("环境", f"Python {env.get('python', '?')}，{env.get('os', '?')}"),
        ("目录", info.get("dir", "")),
    ]
    if info.get("inputs"):
        lines.append(("输入", json.dumps(info["inputs"], ensure_ascii=False)))
    if info.get("summary"):
        lines.append(("摘要", json.dumps(info["summary"], ensure_ascii=False)))
    if info.get("error"):
        lines.append(("错误", f"{info['error']['type']}：{info['error']['message']}"))
    for label, value in lines:
        click.echo(f"{label}    {value}")


@runs.command("latest")
@click.argument("dataset", metavar="数据集")
@click.option("--stage", required=True, help="阶段，例如 train、eval。")
def latest_cmd(dataset: str, stage: str) -> None:
    """某个数据集某个阶段最近一次成功的运行（必须指定数据集）。"""
    info = latest_run(dataset=dataset, stage=stage)
    if info is None:
        raise RunNotFoundError(
            f"数据集 {dataset} 还没有成功的 {stage} 运行",
            hint="用 pitchside runs list 查看全部运行",
        )
    click.echo(info["ref"])


def _tree(node: LineageNode, prefix: str = "", last: bool = True, top: bool = True) -> list[str]:
    """把来源链画成树。"""
    if node.record is not None:
        info = node.record
        text = f"{node.value}   {info.get('stage', '')}   {STATUS_TEXT.get(info.get('status'), info.get('status'))}   {_time(info)}"
    else:
        text = node.value if len(node.value) <= 40 else node.value[:40] + "…"
    label = f"{node.name}: {text}" if node.name else text
    lines = [label] if top else [prefix + ("└── " if last else "├── ") + label]
    child_prefix = "" if top else prefix + ("    " if last else "│   ")
    for i, child in enumerate(node.children):
        lines += _tree(child, child_prefix, i == len(node.children) - 1, top=False)
    return lines

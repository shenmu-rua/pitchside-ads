"""pitchside registry：查看注册表、生成配置模板、核对配置与代码（ADR 0018，注册表第三版）。

注册表里的东西（格式、划分方法、检查项）都是在代码里登记的；这组命令让人不读代码也能知道有哪些可选、
每一项有什么参数，并把配置和代码对一遍账。
"""

import difflib
import importlib
import json

import click

from pitchside_ads.cli.table import format_table
from pitchside_ads.common.errors import ConfigError, NotRegisteredError
from pitchside_ads.common.registry import Registry
from pitchside_ads.data.core.config import load_dataset_config

# 表名 → (模块, 变量名)。用到时才导入：查看读取器表不需要加载质检子包
TABLES = {
    "football": ("pitchside_ads.football.registry", "STAGES"),
    "readers": ("pitchside_ads.data.convert.registry", "READERS"),
    "writers": ("pitchside_ads.data.convert.registry", "WRITERS"),
    "splitters": ("pitchside_ads.data.split.registry", "SPLITTERS"),
    "checks": ("pitchside_ads.data.validate.registry", "CHECKS"),
    "trainers": ("pitchside_ads.train.registry", "TRAINERS"),
    "predictors": ("pitchside_ads.models.predictor", "PREDICTORS"),
    "exporters": ("pitchside_ads.models.exporter", "EXPORTERS"),
    "sources": ("pitchside_ads.infer.frames", "FRAME_SOURCES"),
    "outputs": ("pitchside_ads.infer.output", "OUTPUTS"),
}
COST = {"light": "轻", "heavy": "重"}
GATE = {"pre": "前置", "post": "后置", "both": "前置、后置"}


def load_table(name: str) -> Registry:
    """按表名取出注册表；表名写错时提示相近的名字。"""
    if name not in TABLES:
        close = difflib.get_close_matches(name, list(TABLES), n=1, cutoff=0.6)
        guess = f"是不是想写 {close[0]}？" if close else ""
        raise NotRegisteredError(
            f"没有名为“{name}”的注册表", hint=f"{guess}可选的有：{'、'.join(TABLES)}"
        )
    module, attr = TABLES[name]
    return getattr(importlib.import_module(module), attr)


def _params(params: dict) -> str:
    """参数写成一行 JSON（也是合法的 YAML），元组写成列表。"""
    return json.dumps(params, ensure_ascii=False)


@click.group("registry")
def registry_group() -> None:
    """查看注册表、生成配置模板、核对配置与代码。"""


@registry_group.command("doctor")
def doctor_cmd() -> None:
    """核对插件发现和配置签名。可选依赖未装只提示，导入异常或签名错误会失败。"""
    issues = []
    for name in TABLES:
        reg = load_table(name)
        issues.extend(
            f"{name} / {module} 导入失败：{error}" for module, error in reg.broken.items()
        )
        for entry in reg.entries():
            try:
                reg.template(entry.name)
                missing = reg.missing(entry.name)
                if missing:
                    click.echo(f"{name}/{entry.name} 缺少可选依赖：{', '.join(missing)}")
            except (NameError, TypeError, ValueError, ConfigError) as exc:
                issues.append(f"{name}/{entry.name}：{exc}")
    if issues:
        raise ConfigError("\n".join(issues))
    click.echo(f"已核对 {len(TABLES)} 张注册表")


@registry_group.command("list")
@click.argument("table", required=False, metavar="[表]")
def list_cmd(table: str | None) -> None:
    """列出注册表；给出表名时列出这张表里的每一项、说明和参数。"""
    if table is None:
        rows = [[name, str(len(load_table(name))), load_table(name).kind] for name in TABLES]
        for line in format_table(["表", "项数", "登记的是"], rows):
            click.echo(line)
        return
    reg = load_table(table)
    rows = []
    for entry in reg.entries():
        extra = (
            f"{COST[entry.meta['cost']]}，{GATE[entry.meta['gate']]}"
            if "cost" in entry.meta
            else ""
        )
        missing = reg.missing(entry.name)
        how = f"uv sync --extra {entry.meta['extra']}" if entry.meta.get("extra") else "安装它们"
        state = f"缺少 {'、'.join(missing)}（{how}）" if missing else "可用"
        params = _params(reg.template(entry.name))
        rows.append([entry.name, entry.description, extra or "—", state, params])
    for line in format_table(["名字", "说明", "代价与关口", "状态", "参数（默认值）"], rows):
        click.echo(line)
    for module, error in reg.broken.items():
        click.echo(f"导入失败：{module}（{error}），其中的{reg.kind}不可用")


@registry_group.command("scaffold")
@click.argument("table", metavar="表")
def scaffold_cmd(table: str) -> None:
    """从代码生成配置模板：每一项一行，参数取函数签名里的默认值。可以直接贴进数据集配置。"""
    reg = load_table(table)
    section = {"checks": "checks", "splitters": "split_methods"}.get(table, table)
    click.echo(f"# 由 pitchside registry scaffold {table} 生成：参数和默认值取自代码里的函数签名")
    click.echo(f"{section}:")
    for entry in reg.entries():
        note = entry.description
        if "cost" in entry.meta:
            note += f"（{COST[entry.meta['cost']]}，{GATE[entry.meta['gate']]}）"
        click.echo(f"  {entry.name}: {{params: {_params(reg.template(entry.name))}}}  # {note}")


@registry_group.command("check")
@click.argument("dataset", metavar="数据集")
def check_cmd(dataset: str) -> None:
    """配置与代码对账：列出数据集配置里所有对不上的地方。有问题时退出码为 1。"""
    from pitchside_ads.data.pipeline import (
        reconcile_config,  # 用到时才导入：编排会加载数据模块的各个子包
    )

    cfg = load_dataset_config(dataset)
    problems, notes = reconcile_config(cfg)
    for note in notes:
        click.echo(f"提示：{note}")
    for problem in problems:
        click.echo(f"  - {problem}")
    if problems:
        raise ConfigError(
            f"{cfg.where} 与代码对不上，共 {len(problems)} 处", hint="按上面每一条的提示修改配置"
        )
    click.echo(f"{cfg.where} 与代码一致")

"""pitchside train：用配方训练（ADR 0020、0021）。命令行只解析参数、调用训练流程、输出结果。"""

import json
import subprocess

import click

from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.run import start_run
from pitchside_ads.train.recipe import load_recipe
from pitchside_ads.train.service import PreflightError, plan_rerun, plan_training, run_training
from pitchside_ads.train.tracking import ui_command

SET_HELP = "覆盖配方里的一项，可以写多次，例如 --set framework.epochs=3。"


@click.group("train")
def train_group() -> None:
    """训练：只通过配方 configs/train/<名称>.yaml 进行。"""


def _plan(name: str, sets: tuple[str, ...]):
    """预检；有问题时先逐条列出，再按统一的格式报错。"""
    recipe = load_recipe(name)
    try:
        return recipe, plan_training(recipe, list(sets))
    except PreflightError as exc:
        for i, problem in enumerate(exc.problems, 1):
            click.echo(f"  {i}. {problem}")
        raise


@train_group.command("check")
@click.argument("name", metavar="配方")
@click.option("--set", "sets", multiple=True, metavar="键=值", help=SET_HELP)
def check_cmd(name: str, sets: tuple[str, ...]) -> None:
    """只做预检：一次列出全部问题。不训练，也不留运行记录，改了配方可以反复执行。"""
    recipe, plan = _plan(name, sets)
    click.echo(f"预检通过：{name}")
    click.echo(f"  数据集：{plan.config['dataset']}（配方里写的是 {recipe.dataset}）")
    click.echo(
        f"  训练器：{plan.trainer_name} {json.dumps(plan.config['trainer']['params'], ensure_ascii=False)}"
    )
    for o in plan.overrides:
        click.echo(f"  覆盖：{o.key} {o.old!r} → {o.new!r}（{o.source}）")


@train_group.command("run")
@click.argument("name", metavar="配方")
@click.option("--set", "sets", multiple=True, metavar="键=值", help=SET_HELP)
def run_cmd(name: str, sets: tuple[str, ...]) -> None:
    """预检通过后训练。实际生效的配置、覆盖项、输入都记进运行目录。"""
    _, plan = _plan(name, sets)
    command = " ".join(["pitchside train run", name, *(f"--set {s}" for s in sets)])
    with start_run(
        "train", dataset=plan.version.dataset, command=command, config=plan.config
    ) as run:
        result = run_training(plan, run=run)
    metrics = "，".join(f"{k} {v:.3f}" for k, v in result.metrics.items())
    click.echo(f"训练完成：{run.ref}")
    click.echo(f"  指标（最好的一轮）：{metrics}")
    click.echo(f"  权重：{_rel(result.weights)}")
    click.echo(f"  每轮指标：{_rel(run.dir / 'metrics.csv')}")


@train_group.command("rerun")
@click.argument("ref", metavar="运行")
def rerun_cmd(ref: str) -> None:
    """按一次训练实际生效的配置复现它，数据集锁定在当时的版本。"""
    try:
        original, plan = plan_rerun(ref)
    except PreflightError as exc:
        for i, problem in enumerate(exc.problems, 1):
            click.echo(f"  {i}. {problem}")
        raise
    with start_run(
        "train",
        dataset=plan.version.dataset,
        command=f"pitchside train rerun {original}",
        config=plan.config,
    ) as run:
        run.add_input("rerun_of", original)
        result = run_training(plan, run=run)
    click.echo(f"复现完成：{run.ref}（复现的是 {original}）")
    click.echo(f"  数据集：{plan.config['dataset']}")
    click.echo(
        f"  指标（最好的一轮）：{'，'.join(f'{k} {v:.3f}' for k, v in result.metrics.items())}"
    )


@train_group.command("ui")
@click.option("--port", default=5000, show_default=True, help="本地界面的端口。")
def ui_cmd(port: int) -> None:
    """打开本地 MLflow 界面，浏览、对比各次训练。按 Ctrl+C 结束。"""
    command = ui_command(port=port)
    click.echo(f"本地 MLflow：http://127.0.0.1:{port}（数据在工作区的 mlflow/ 下；按 Ctrl+C 结束）")
    subprocess.run(command, check=False)


def _rel(path) -> str:
    return path.relative_to(get_workspace()).as_posix()

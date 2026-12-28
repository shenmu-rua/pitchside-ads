"""pitchside infer：按推理配置推理（ADR 0029、0030）。命令行只解析参数、调用推理流程、输出结果。"""

from dataclasses import replace

import click

from pitchside_ads.cli.table import format_table
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.perf import format_seconds
from pitchside_ads.common.run import start_run
from pitchside_ads.infer.config import load_infer_config
from pitchside_ads.infer.pipeline import run_pipeline
from pitchside_ads.infer.service import STAGES, plan_inference, run_serial


@click.group("infer")
def infer_group() -> None:
    """推理：按 configs/infer/<名称>.yaml 读帧、预测、绘制、输出。"""


@infer_group.command("run")
@click.argument("name", metavar="推理配置")
@click.option(
    "--threads/--serial",
    "threads",
    default=None,
    help="用多线程流水线还是串行循环；不写时按配置的 pipeline.threads。",
)
def run_cmd(name: str, threads: bool | None) -> None:
    """推理一次，记录为一次运行；最后给出分段耗时表。"""
    config = load_infer_config(name)
    if threads is not None:
        config = replace(config, pipeline=replace(config.pipeline, threads=threads))
    plan = plan_inference(config)
    backend = config.backend or plan.model.card.predictor
    recorded = {**config.to_dict(), "backend": backend, "thresholds": plan.thresholds}
    with start_run(
        "infer", dataset=plan.model.card.dataset.partition("@")[0], config=recorded
    ) as run:
        run.add_input("model", plan.model.card.ref)
        result = (run_pipeline if config.pipeline.threads else run_serial)(plan, run=run)
        run.summary.update(result)
    thresholds = "，".join(f"{k} {v:g}" for k, v in plan.thresholds.items())
    spec = config.pipeline
    how = (
        f"流水线，{'实时' if spec.mode == 'realtime' else '离线'}，队列上限 {spec.queue_size}"
        if spec.threads
        else "串行"
    )
    click.echo(f"推理完成：{run.ref}（{how}）")
    click.echo(
        f"  帧源：{config.source.type}；模型：{plan.model.card.display_name}；后端：{backend}；阈值：{thresholds}"
    )
    stopped = "（中途被叫停）" if result["stopped"] else ""
    click.echo(
        f"  共 {result['frames']} 帧，用时 {format_seconds(result['seconds'])}，每秒 {result['fps']} 帧{stopped}"
    )
    if result.get("dropped"):
        click.echo(f"  实时模式下丢掉了 {result['dropped']} 帧旧画面（后面的阶段跟不上）")
    perf = run.summary.get("perf", {})
    for line in stage_table(perf):
        click.echo(f"  {line}")
    for line in estimate(perf):
        click.echo(f"  {line}")
    files = sorted(
        p.name
        for p in run.dir.iterdir()
        if p.name not in ("run.json", "run.log", "config.yaml", "perf.jsonl")
    )
    click.echo(
        f"  输出：{run.dir.relative_to(get_workspace()).as_posix()}/ 下的 {'、'.join(files) or '（没有文件）'}"
    )


def stage_table(perf: dict) -> list[str]:
    """分段耗时表：每一段的平均、P95、占总时间的比例。"""
    total = sum(perf[s]["total_s"] for s in STAGES if s in perf) or 1.0
    rows = [
        [
            s,
            format_seconds(perf[s]["mean_s"]),
            format_seconds(perf[s]["p95_s"]),
            f"{perf[s]['total_s'] / total:.0%}",
        ]
        for s in STAGES
        if s in perf
    ]
    return ["分段耗时（每帧）：", *format_table(["阶段", "平均", "P95", "占比"], rows)]


def estimate(perf: dict) -> list[str]:
    """按分段耗时估算：串行每帧要走完所有阶段；流水线的吞吐量由最慢的一段决定。"""
    means = {s: perf[s]["mean_s"] for s in STAGES if s in perf}
    if not means or not all(means.values()):
        return []
    slowest = max(means, key=means.get)
    serial, pipeline = 1 / sum(means.values()), 1 / means[slowest]
    return [
        f"估算：串行每秒约 {serial:.1f} 帧；流水线每秒最多约 {pipeline:.1f} 帧（最慢的一段是“{slowest}”）"
    ]

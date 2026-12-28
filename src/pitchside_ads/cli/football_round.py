"""从训练待标池建立预标计划与人工复核结果。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.data.convert.annotation_round import compare, propose, review

_FOLDER = click.Path(exists=True, file_okay=False, path_type=Path)
_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
_OUTPUT = click.Path(path_type=Path)
_ERRORS = (
    PitchsideError,
    OSError,
    TypeError,
    ValueError,
    KeyError,
    IndexError,
    AttributeError,
    ArithmeticError,
)


@click.group()
def main():
    """主动选图、随机对照和标注复核。"""


@main.command("propose")
@click.argument("pool", type=_FOLDER)
@click.option("--pool-sha256", required=True)
@click.option("--budget", required=True, type=click.IntRange(min=1))
@click.option("--seed", default=42, show_default=True)
@click.option("--model", help="可选的本地水平框检测模型归档名。")
@click.option("--target", required=True, type=_OUTPUT)
def make_round(pool, pool_sha256, budget, seed, model, target):
    """生成两组等预算任务，人工结果留空。"""
    try:
        result = propose(
            pool, target, pool_sha256=pool_sha256, budget=budget, seed=seed, model=model
        )
    except _ERRORS as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"每组 {result['budget']} 张，重叠 {result['overlap']} 张")
    click.echo(f"plan_sha256={result['plan_sha256']}")


@main.command("review")
@click.argument("pool", type=_FOLDER)
@click.argument("plan_dir", type=_FOLDER)
@click.option("--plan-sha256", required=True)
@click.option("--arm", required=True, type=click.Choice(["active", "random"]))
@click.option("--submitted", required=True, type=_FILE)
@click.option("--baseline", type=_FILE, help="首次人工提交，供统计后续找回的漏标。")
@click.option("--score", default=0.8, type=click.FloatRange(0, 1), show_default=True)
@click.option(
    "--iou", "min_iou", default=0.5, type=click.FloatRange(0, 1, min_open=True), show_default=True
)
@click.option("--target", required=True, type=_OUTPUT)
def review_round(pool, plan_dir, plan_sha256, arm, submitted, baseline, score, min_iou, target):
    """只将明确提交、完整复核的图片写入候选训练来源。"""
    try:
        result = review(
            pool,
            plan_dir,
            target,
            plan_sha256=plan_sha256,
            arm=arm,
            submitted=submitted,
            baseline=baseline,
            score=score,
            min_iou=min_iou,
        )
    except _ERRORS as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(
        f"人工修改 {result['changed_images']}/{result['images']} 张（{result['changed_ratio']:.2%}）"
    )
    click.echo(f"复核疑点 {len(result['suspects'])} 条")
    if result["recovered"] is not None:
        click.echo(f"人工找回 {result['recovered']} 个漏标")
    click.echo(f"dataset_fingerprint={result['dataset_fingerprint']}")


@main.command("compare")
@click.argument("plan_dir", type=_FOLDER)
@click.argument("table", type=_FILE)
@click.option("--plan-sha256", required=True)
@click.option("--target", required=True, type=_OUTPUT)
def compare_round(plan_dir, table, plan_sha256, target):
    """复算已登记的验证对照计数，无需加载模型。"""
    try:
        result = compare(plan_dir, table, target, plan_sha256=plan_sha256)
    except _ERRORS as exc:
        raise click.ClickException(str(exc)) from None
    click.echo("仅按登记的验证计数复算，未独立验证运行真实性。")
    for name, row in result["changes"].items():
        delta = row["f1_change"]
        score = "不可计算" if delta is None else f"{100 * delta:+.2f} 个百分点"
        click.echo(
            f"{name} F1 变化 {score}，误报减少 {row['fp_decrease']} 个，每千帧减少 {row['fp_per_1000_decrease']:.3f} 个"
        )


if __name__ == "__main__":
    main()

"""pitchside model：列出、查看模型，设别名（ADR 0023）。只读模型说明，不加载权重。"""

import click

from pitchside_ads.cli.table import format_table
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.perf import format_seconds
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.version import load_version
from pitchside_ads.eval.football_holdout import check_generic_split
from pitchside_ads.models.bench import bench_backends
from pitchside_ads.models.catalog import (
    find_model,
    list_models,
    set_alias,
    verify_export_file,
    verify_weights,
)
from pitchside_ads.models.exporter import EXPORTERS, check_export, run_export


class ModelCheckError(PitchsideError):
    """模型核对没有通过。"""


@click.group("model")
def model_group() -> None:
    """模型：一个模型就是一次成功的训练运行。"""


@model_group.command("list")
@click.option(
    "--dataset", metavar="数据集", help="只列出这个数据集的模型（名称或 名称@版本编号）。"
)
@click.option("--sort", metavar="指标", help="按这个指标从高到低排，例如 mAP50-95。")
def list_cmd(dataset: str | None, sort: str | None) -> None:
    """列出模型：只读模型说明，不加载权重。"""
    entries = list_models(dataset=dataset, sort=sort)
    if not entries:
        click.echo("还没有模型：用 pitchside train run 训练一个")
        return
    rows = [
        [
            e.card.display_name,
            "、".join(e.card.aliases) or "—",
            e.card.dataset,
            *(
                f"{e.card.metrics[k]:.3f}" if k in e.card.metrics else "—"
                for k in ("mAP50", "mAP50-95")
            ),
            e.card.ref,
        ]
        for e in entries
    ]
    for line in format_table(["显示名", "别名", "数据集", "mAP50", "mAP50-95", "引用"], rows):
        click.echo(line)


@model_group.command("show")
@click.argument("name", metavar="模型")
def show_cmd(name: str) -> None:
    """查看一个模型（引用、别名、显示名都可以），并核对权重的 md5。"""
    entry = find_model(name)
    card = entry.card
    click.echo(f"{card.display_name}（{card.ref}）")
    for label, value in (
        ("别名", "、".join(card.aliases) or "—"),
        ("架构", f"{card.arch}（{card.task}），输入尺寸 {card.imgsz}"),
        ("任务", card.task),
        ("用途", "仅限模拟验证" if card.simulated else "非模拟"),
        ("类别", "、".join(card.classes)),
        ("数据集", f"{card.dataset}（{card.dataset_fp[:24]}…）"),
        ("指标", "，".join(f"{k} {v:.3f}" for k, v in card.metrics.items())),
        ("权重", entry.weights.relative_to(get_workspace()).as_posix()),
        ("MLflow", card.mlflow_run or "—"),
        (
            "推理阈值",
            "，".join(f"{k} {v}" for k, v in card.thresholds.items())
            + f"（来自 {card.thresholds_from}）"
            if card.thresholds
            else "—",
        ),
    ):
        click.echo(f"  {label}：{value}")
    for record in card.exports:
        state = "；".join(verify_export_file(entry, record)) or "md5 一致"
        params = "，".join(f"{k}={v}" for k, v in record["params"].items())
        click.echo(f"  导出：{record['format']} {record['file']}（{params}；{state}）")
    problems = verify_weights(entry)
    if problems:
        raise ModelCheckError(problems[0], hint="不要使用这个权重；重新训练，或者找回原来的文件")
    click.echo("  权重核对：md5 一致")


@model_group.command("alias")
@click.argument("name", metavar="模型")
@click.argument("alias", metavar="别名")
def alias_cmd(name: str, alias: str) -> None:
    """给模型起别名。同一个别名只能指向一个模型。"""
    previous = set_alias(name, alias)
    target = find_model(alias)
    moved = f"（原来指向 {previous}）" if previous else ""
    click.echo(f"别名 {alias} → {target.card.ref}{moved}")


@model_group.command("export")
@click.argument("name", metavar="模型")
@click.option(
    "--format",
    "fmt",
    required=True,
    help="导出格式，例如 onnx；pitchside registry list exporters 查看全部。",
)
@click.option("--imgsz", type=int, help="输入尺寸；默认用模型训练时的。")
@click.option("--opset", type=int, help="ONNX 算子集版本。")
@click.option("--dynamic", is_flag=True, default=None, help="输入尺寸可变。")
@click.option(
    "--check-images",
    default=20,
    show_default=True,
    help="导出后用测试集的几张图核对；0 表示不核对。",
)
def export_cmd(
    name: str,
    fmt: str,
    imgsz: int | None,
    opset: int | None,
    dynamic: bool | None,
    check_images: int,
) -> None:
    """把模型导出成别的格式，结果放进训练运行的 exports/，并记进模型说明。"""
    entry = find_model(name)
    if check_images:
        check_generic_split(entry.card.dataset)
    given = {"imgsz": imgsz, "opset": opset, "dynamic": dynamic}
    accepted = {p.name for p in EXPORTERS.params(fmt)} if fmt in EXPORTERS else set()
    record = run_export(
        entry, fmt, **{k: v for k, v in given.items() if v is not None and k in accepted}
    )
    path = entry.dir / record["file"]
    click.echo(
        f"导出完成：{path.relative_to(get_workspace()).as_posix()}（{path.stat().st_size / 1e6:.1f} MB）"
    )
    click.echo(f"  模型：{entry.card.display_name}（{entry.card.ref}）")
    click.echo("  参数：" + "，".join(f"{k}={v}" for k, v in record["params"].items()))
    click.echo("  工具：" + "，".join(f"{k} {v}" for k, v in record["tools"].items()))
    click.echo(f"  md5：{record['md5']}")
    if check_images:
        result = check_export(entry, record, test_images(entry, check_images))
        click.echo(
            f"  核对（测试集 {result['images']} 张图，置信度 ≥ {result['conf']}）：原模型 {result['reference_boxes']} 个框，"
            f"导出后 {result['candidate_boxes']} 个，配上 {result['matched']} 个（{result['matched_ratio']:.0%}）；"
            f"框最大偏移 {result['max_shift_px']} 像素，置信度最大差 {result['max_score_diff']}"
        )
        click.echo(
            f"  精度要重新评估才算数：pitchside eval run {entry.card.display_name} --predictor {result['predictor']}"
        )


@model_group.command("bench")
@click.argument("name", metavar="模型")
@click.option(
    "--backends",
    default="ultralytics,onnx",
    show_default=True,
    help="要比较的后端（预测器），用逗号分隔。",
)
@click.option("--images", "count", default=10, show_default=True, help="用测试集的几张图轮流测。")
@click.option("--repeat", default=20, show_default=True, help="每个后端测几次。")
@click.option("--warmup", default=3, show_default=True, help="正式测之前先跑几次（不计入）。")
def bench_cmd(name: str, backends: str, count: int, repeat: int, warmup: int) -> None:
    """比较各个后端单张图的耗时分布。记录为一次运行。"""
    entry = find_model(name)
    check_generic_split(entry.card.dataset)
    names = [b.strip() for b in backends.split(",") if b.strip()]
    config = {
        "model": entry.card.ref,
        "backends": names,
        "images": count,
        "repeat": repeat,
        "warmup": warmup,
    }
    dataset = entry.card.dataset.partition("@")[0]
    with start_run("bench", dataset=dataset, config=config) as run:
        results = bench_backends(
            entry, names, test_images(entry, count), repeat=repeat, warmup=warmup
        )
        run.summary.update(results)
    rows = []
    for backend, r in results.items():
        if "error" in r:
            rows.append([backend, "—", "—", "—", "—", r["error"]])
        else:
            times = (format_seconds(r[k]) for k in ("mean_s", "median_s", "p95_s"))
            rows.append([backend, *times, f"{r['fps']:.1f}", ""])
    click.echo(
        f"{entry.card.display_name}：单张图的耗时（预热 {warmup} 次，测 {repeat} 次，轮流用测试集的 {count} 张图）"
    )
    for line in format_table(["后端", "平均", "中位数", "P95", "每秒张数", "说明"], rows):
        click.echo(f"  {line}")
    click.echo(f"记录：{run.ref}")


def test_images(entry, limit: int) -> list:
    """模型训练时那个数据集版本的测试集，前 limit 张图。"""
    check_generic_split(entry.card.dataset)
    name, _, ref = entry.card.dataset.partition("@")
    version = load_version(name, ref)
    folder = (version.path / version.info["export"]["data_yaml"]).parent / "test" / "images"
    return [folder / sid for sid in version.split().ids("test")[:limit]]

"""pitchside eval：评估模型（ADR 0024～0026）。命令行只解析参数、调用评估、输出结果。"""

import click

from pitchside_ads.cli.table import format_table
from pitchside_ads.common.fingerprint import HashCache
from pitchside_ads.common.paths import cache_file, get_workspace
from pitchside_ads.common.run import start_run
from pitchside_ads.common.runs import find_run
from pitchside_ads.data.pipeline import HASH_CACHE
from pitchside_ads.eval.analysis import ANALYSIS_CONF, KIND_TEXT, KINDS, choose_thresholds
from pitchside_ads.eval.compare import group_by_comparable, list_evaluations
from pitchside_ads.eval.errors import error_report, load_evaluation
from pitchside_ads.eval.gate import GateError, check_gate
from pitchside_ads.eval.service import METRICS, PREDICTIONS, EvalParams, run_eval
from pitchside_ads.eval.thresholds import check_threshold_source
from pitchside_ads.models.catalog import set_thresholds

SIZE_TEXT = {"small": "小", "medium": "中", "large": "大"}


@click.group("eval")
def eval_group() -> None:
    """评估：在对的数据上评，只和能比的比。"""


@eval_group.command("run")
@click.argument("model", metavar="模型")
@click.option(
    "--data", metavar="数据集@版本", help="用别的数据集版本评估（需要同时加 --allow-other-data）。"
)
@click.option("--part", default="test", show_default=True, help="用哪一份：train、val 或 test。")
@click.option(
    "--allow-other-data",
    is_flag=True,
    help="允许用训练时以外的数据集版本评估；会统计与训练集的重叠。",
)
@click.option("--predictor", help="用哪个预测器；默认取模型说明里写的。")
@click.option(
    "--conf", default=0.001, show_default=True, help="置信度阈值（评估要很低，不是推理阈值）。"
)
@click.option("--iou", default=0.7, show_default=True, help="NMS 的 IoU 阈值。")
@click.option("--imgsz", default=0, help="输入尺寸；默认用模型训练时的。")
@click.option("--batch", default=16, show_default=True, help="每批几张图。")
def run_cmd(model, data, part, allow_other_data, predictor, conf, iou, imgsz, batch) -> None:
    """评估一个模型（引用、别名、显示名都可以）：默认用训练时那个数据集版本的测试集。"""
    with HashCache(cache_file(HASH_CACHE)) as cache:
        try:
            target = check_gate(
                model,
                data=data,
                part=part,
                allow_other_data=allow_other_data,
                cache=cache,
                generic=True,
            )
        except GateError as exc:
            for i, problem in enumerate(exc.problems, 1):
                click.echo(f"  {i}. {problem}")
            raise
    params = EvalParams(conf=conf, iou=iou, imgsz=imgsz, batch=batch)
    config = {"model": target.model.card.ref, "dataset": f"{target.version.dataset}@{target.version.version}",
              "part": part, "predictor": predictor or target.model.card.predictor, "params": params.resolved(target)}  # fmt: skip
    command = (
        f"pitchside eval run {model}"
        + (f" --data {data}" if data else "")
        + (f" --part {part}" if part != "test" else "")
    )
    with start_run("eval", dataset=target.version.dataset, command=command, config=config) as run:
        metrics = run_eval(target, params, run=run, predictor=predictor)
    for line in report(metrics):
        click.echo(line)
    click.echo(f"评估完成：{run.ref}")
    click.echo(f"  预测：{_rel(run.dir / PREDICTIONS)}；指标：{_rel(run.dir / METRICS)}")


@eval_group.command("compare")
@click.option("--dataset", metavar="数据集", help="只看这个数据集的评估（名称或 名称@版本编号）。")
@click.option("--all-groups", is_flag=True, help="把条件不同的评估也分组列出来。")
def compare_cmd(dataset: str | None, all_groups: bool) -> None:
    """比较评估：只把可比较指纹相同的评估放在同一张表里。"""
    groups = group_by_comparable(list_evaluations(dataset))
    if not groups:
        click.echo("还没有完成的评估：用 pitchside eval run 评估一个模型")
        return
    for group in groups if all_groups else groups[:1]:
        first = group[0].metrics
        params = first["params"]
        click.echo(
            f"评估口径 {first.get('geometry', '历史记录未标明')} · 可比较指纹 {first['comparable'][:24]}…（{first['dataset']} 的 {first['part']}，"
            f"{first['images']} 张图，conf={params['conf']}，imgsz={params['imgsz']}）"
        )
        classes = list(first["per_class"])
        rows = [
            [e.metrics["model"], e.metrics.get("predictor", ""), _num(e.metrics["mAP50"]), _num(e.metrics["mAP50-95"]),
             *(_num(e.metrics["per_class"][c]["AP50"]) for c in classes), e.ref]
            for e in group
        ]  # fmt: skip
        header = ["模型", "预测器", "mAP50", "mAP50-95", *(f"{c} AP50" for c in classes), "评估"]
        for line in format_table(header, rows):
            click.echo(f"  {line}")
    others = sum(len(g) for g in groups[1:])
    if others and not all_groups:
        click.echo(f"另有 {others} 次评估因条件不同未列入（加 --all-groups 分组查看）")


@eval_group.command("errors")
@click.argument("ref", metavar="评估")
@click.option(
    "--conf",
    default=ANALYSIS_CONF,
    show_default=True,
    help="只看置信度不低于它的框（推理时会输出的框）。",
)
@click.option("--samples", "per_kind", default=4, show_default=True, help="每种错误画几张样例图。")
@click.option(
    "--min-recall", default=0.9, show_default=True, help="选推理阈值时，召回率至少要达到多少。"
)
@click.option("--apply-thresholds", is_flag=True, help="把选出的每类推理阈值写进模型说明。")
def errors_cmd(
    ref: str, conf: float, per_kind: int, min_recall: float, apply_thresholds: bool
) -> None:
    """错误分析：漏检，以及重复框、类别错、定位不准、背景误报四种误检；按类别、目标大小统计，画出样例图。"""
    if apply_thresholds:  # 先确认能写回，再做分析：不让人看完一大段输出才发现白跑了
        check_threshold_source(load_evaluation(ref)[0])
    summary, folder = error_report(ref, conf=conf, per_kind=per_kind)
    header = ["", *(KIND_TEXT[k] for k in KINDS)]
    rows = [["全部", *(str(summary["total"][k]) for k in KINDS)]]
    rows += [[c, *(str(v[k]) for k in KINDS)] for c, v in summary["by_class"].items()]
    rows += [
        [SIZE_TEXT[s] + "目标", *(str(v[k]) for k in KINDS)] for s, v in summary["by_size"].items()
    ]
    for line in format_table(header, rows):
        click.echo(line)
    if summary["confused"]:
        click.echo(
            "类别错（真实 → 预测）："
            + "，".join(f"{k} {v} 次" for k, v in summary["confused"].items())
        )
    if not summary["font"]:
        click.echo(
            "注意：没有找到中文字体，样例图上用类别名；可以用环境变量 PITCHSIDE_FONT 指定字体文件"
        )
    click.echo(f"样例图与统计：{_rel(folder)}/（置信度 ≥ {conf}）")
    metrics, _, samples, predictions, _ = load_evaluation(ref)
    chosen = choose_thresholds(
        samples, predictions, list(metrics["per_class"]), min_recall=min_recall
    )
    rows = [
        [
            c,
            f"{v['threshold']:.3f}",
            f"{v['precision']:.3f}",
            f"{v['recall']:.3f}",
            "是" if v["reached"] else "否（取 F1 最高）",
        ]
        for c, v in chosen.items()
    ]
    click.echo(f"每类推理阈值（召回率不低于 {min_recall} 时精确率最高）：")
    for line in format_table(
        ["类别", "阈值", "精确率", "召回率", f"召回率达到 {min_recall}"], rows
    ):
        click.echo(f"  {line}")
    if apply_thresholds:
        entry = set_thresholds(
            metrics["model"], {c: v["threshold"] for c, v in chosen.items()}, find_run(ref)["ref"]
        )
        click.echo(f"已写进模型说明：{entry.card.ref}（推理时从这里读阈值）")


def report(metrics: dict) -> list[str]:
    """把 metrics.json 排成几张小表。"""
    lines = [
        f"水平外接框评估 · 模型 {metrics['model']}，数据 {metrics['dataset']} 的 {metrics['part']}：{metrics['images']} 张图，{metrics['instances']} 个目标"
    ]
    if metrics.get("overlap"):
        lines.append(
            f"注意：其中 {metrics['overlap']['images']} 张和训练集内容相同，这个结果要打折扣"
        )
    rows = [
        [c, str(v["instances"]), _num(v["AP50"]), _num(v["AP50-95"])]
        for c, v in metrics["per_class"].items()
    ]
    rows.append(
        ["全部", str(metrics["instances"]), _num(metrics["mAP50"]), _num(metrics["mAP50-95"])]
    )
    lines += format_table(["类别", "目标", "AP50", "AP50-95"], rows)
    sizes = "，".join(
        f"{SIZE_TEXT[k]} {_num(v['mAP50-95'])}（{v['instances']} 个）"
        for k, v in metrics["by_size"].items()
    )
    lines.append(f"按目标大小的 mAP50-95：{sizes}")
    confusion = metrics["confusion"]
    lines.append("混淆矩阵（置信度 ≥ 0.25，IoU ≥ 0.45；行是预测，列是真实）：")
    labels = ["背景" if x == "background" else x for x in confusion["labels"]]
    lines += format_table(
        ["", *labels], [[labels[i], *map(str, row)] for i, row in enumerate(confusion["matrix"])]
    )
    return lines


def _num(value) -> str:
    return "—" if value is None else f"{value:.3f}"


def _rel(path) -> str:
    return path.relative_to(get_workspace()).as_posix()

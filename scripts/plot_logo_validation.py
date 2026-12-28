"""只读标志旋转框验证归档，导出论文对照图和可复核计数。"""

from pathlib import Path

import click
from diagnose_logo import _validated
from verify_football_eval import _check, _run

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import run_dir, runs_dir
from pitchside_ads.common.run import CONFIG_FILE
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.eval.logo_figures import write_report
from pitchside_ads.eval.logo_validation import NAME, Validation, build_report
from pitchside_ads.football.bundle import new_output


def _load(ref: str) -> Validation:
    _check(
        ref.startswith("football-logo-ee/obb-eval/") and RUN_REF.fullmatch(ref),
        "必须使用完整标志验证引用",
    )
    dataset, stage, run_id = ref.split("/")
    folder = run_dir(stage, run_id, dataset)
    # 只用运行配置判断分区。对不合格引用不打开指标、预测或运行摘要。
    config = read_yaml(folder / CONFIG_FILE)
    _check(
        config.get("part") == "val"
        and config.get("task") == "obb"
        and config.get("simulated") is False,
        "只接收非模拟标志验证归档",
    )
    proof, rows, sizes, m = _validated(ref)
    _check(
        proof["ok"] is True
        and proof["part"] == "val"
        and proof["ref"] == m["ref"] == ref
        and proof["predictions_sha256"] == m["predictions_sha256"]
        and proof["archived_hashes"] is True,
        "验证回读证据不完整",
    )
    _, evaluation = _run(ref, ("obb-eval",))
    training, info = _run(m["model"], ("train",))
    recipe = read_yaml(training / CONFIG_FILE)
    seed = recipe["framework"].pop("seed")
    _check(
        info["dataset"] == dataset
        and recipe["dataset"] == m["dataset"]
        and recipe["framework"]["imgsz"] == m["imgsz"]
        and all(m[k] == info["inputs"].get(k) for k in ("dataset_fp", "recipe_fp"))
        and hash_file(folder / "metrics.json")
        == evaluation["summary"]["metrics_sha256"]
        == proof["metrics_sha256"],
        "训练来源或验证归档摘要发生变化",
    )
    return Validation(
        seed,
        fingerprint_of(recipe),
        info["code"],
        evaluation["code"],
        proof["metrics_sha256"],
        m,
        rows,
        sizes,
    )


def run(groups, baseline, target):
    """参数先统一检查，再核验各组完整归档。成功后原子发布。"""
    names = [name for name, *_ in groups]
    refs = [ref for _, *ids in groups for ref in ids]
    _check(
        names
        and baseline in names
        and all(NAME.fullmatch(n) for n in names)
        and len(set(n.casefold() for n in names)) == len(names)
        and all(len(g) == 4 for g in groups)
        and len(set(refs)) == len(refs),
        "需要不重名的组、三个独立验证引用和明确基线",
    )
    _check(
        not target.as_posix().startswith("//")
        and not target.resolve().is_relative_to(runs_dir().resolve()),
        "论文结果须写入本机运行目录之外的新目录",
    )
    with new_output(target) as folder:
        archives = {name: [_load(ref) for ref in ids] for name, *ids in groups}
        report = build_report(archives, baseline=baseline)
        return write_report(report, folder)


@click.command()
@click.option("--baseline", required=True, help="作差时使用的基线组名。")
@click.option(
    "--group",
    "groups",
    required=True,
    multiple=True,
    nargs=4,
    metavar="NAME REF1 REF2 REF3",
    help="组名和三个完整标志验证运行引用。可重复。",
)
@click.option("--target", required=True, type=click.Path(path_type=Path), help="新建的输出目录。")
def main(groups, baseline, target):
    """三种子配对验证、错误诊断和论文矢量图。"""
    try:
        with diagnostics_to_stderr():
            sha = run(groups, baseline, target)
    except (
        PitchsideError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        ImportError,
        ArithmeticError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"已核验 {len(groups)} 组验证记录，结果写至 {target}")
    click.echo(f"manifest_sha256={sha}")


if __name__ == "__main__":
    main()

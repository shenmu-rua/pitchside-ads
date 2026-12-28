"""只读预检已提交的足球选模、验证档案和指定测速。不会预测、领取或保留凭据。"""

import json
import os

import click
from select_football import LEGACY
from verify_football_bench import verify as verify_bench
from verify_football_eval import _check, _run, _same, _verify

from pitchside_ads.common import run
from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.eval import board_masks, board_negatives, football_holdout, logo_obb

STAGES = (board_masks.STAGE, board_negatives.STAGE, logo_obb.STAGE)


def preflight(stage: str, bench_ref: str) -> dict:
    """复用 CPU 归档复核和正式授权检查。结果只代表检查时刻，执行时仍须再次授权。"""
    _check(stage in STAGES, "未知正式阶段")
    logo = stage == logo_obb.STAGE
    release = football_holdout.LOGO if logo else football_holdout.BOARD
    _, prefix, val_stage, _ = football_holdout._RELEASES[release]
    timing = verify_bench(bench_ref, formal=True)
    _check(timing["dataset"] == release and timing["formal"] is True, "测速版本与阶段不一致")
    source, model = timing["calibration"], timing["model"]
    folder, info = _run(source, (val_stage,))
    # calibration_for 在读取样本前拒绝测试归档。与正式运行后的递归复核采用相同逻辑。
    val = _verify(source, calibration_for=model)
    _check(val["archived_hashes"] or source in LEGACY, "校准归档缺少预测摘要")
    for key, value in LEGACY.get(source, {}).items():
        _check(val[key] == value, "历史预测外部摘要不匹配")
    fields = [
        "model",
        "dataset",
        "weights_sha256",
        "split_fp",
        "params",
        "threshold",
        "device",
        "predictions_sha256",
        "images",
    ]
    if not logo:
        fields.append("masks_fp")
    _same({k: timing[k] for k in fields}, {k: val[k] for k in fields}, "测速和验证")
    path = folder / "metrics.json"
    frozen = read_json(path)
    _check(
        hash_file(path) == val["metrics_sha256"] == timing["calibration_sha256"],
        "测速与校准指标摘要不一致",
    )
    # authorize 只读 Git、校准档案及已有的执行状态，不能调用 claim 或打开测试分区。
    decision = football_holdout.authorize(frozen, stage)
    commit = decision["choice_commit"]
    doc = json.loads(football_holdout._git("show", f"{commit}:docs/{prefix}-choice.json"))
    winner, fp = football_holdout.verify_choice(frozen, doc)
    primary, secondary = ("AP50-95", "AP50") if logo else ("global_iou", "mean_positive_iou")
    _check(
        fp == decision["choice_fp"]
        and winner["primary"] == val[primary]
        and winner["secondary"] == val[secondary]
        and winner["metrics_sha256"] == val["metrics_sha256"]
        and winner["validation_commit"] == info["code"]["git_commit"]
        and info["code"]["dirty"] is False
        and winner["lock"] == info["code"]["lock"],
        "选模分数、来源代码或摘要与获选校准不一致",
    )
    code = run._code_version()
    _check(
        code["dirty"] is False
        and code["git_commit"]
        and commit.startswith(code["git_commit"])
        and football_holdout._git("rev-parse", "HEAD") == commit,
        "正式测试须使用同一份干净的已提交代码",
    )
    return {
        "ok": True,
        "stage": stage,
        **decision,
        "model": model,
        "calibration": source,
        "calibration_sha256": val["metrics_sha256"],
        "weights_sha256": val["weights_sha256"],
        "threshold": val["threshold"],
        "params": val["params"],
        "device": val["device"],
        "benchmark": bench_ref,
        "benchmark_sha256": timing["metrics_sha256"],
        "same_lock_as_validation": code["lock"] == winner["lock"],
        "claimed": False,
    }


@click.command()
@click.argument("stage", type=click.Choice(STAGES))
@click.argument("bench_ref")
def main(stage, bench_ref):
    """在正式 STAGE 之前核对已提交的获选记录和对应测速 BENCH_REF。"""
    try:
        with diagnostics_to_stderr():
            result = preflight(stage, bench_ref)
    except (
        PitchsideError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ImportError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    main()

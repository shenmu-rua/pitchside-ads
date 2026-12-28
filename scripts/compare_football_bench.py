"""只读核对专项验证和基准，生成同一条件下的精度、速度和资源对照。"""

from dataclasses import replace

import click
from verify_football_bench import verify as verify_bench
from verify_football_eval import _check, _run
from verify_football_eval import verify as verify_validation

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, read_yaml
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.run import CONFIG_FILE
from pitchside_ads.football import bench_compare, bench_profile


def _record(ref, stages):
    folder, info = _run(ref, stages)
    _check(folder.resolve() == runs_dir().resolve() / ref, "运行目录经过链接")
    _check(
        all(x.get("simulated", False) is False for x in (info, info["summary"], info["inputs"])),
        "拒绝模拟记录",
    )
    return folder, info


def validation(model, calibration):
    folder, meta = _record(calibration, ("mask-eval", "obb-eval"))
    _check(
        meta["summary"]["part"] == "val"
        and meta["inputs"]["model"] == model
        and "calibration" not in meta["inputs"],
        "只接受同模型的独立验证记录",
    )
    _, train = _record(model, ("train",))
    _check(train["dataset"] == meta["dataset"], "模型与验证归属不同")
    path = folder / "metrics.json"
    report = read_json(path)
    _check(
        report["part"] == "val"
        and report["thresholds_from"] == calibration
        and report["simulated"] is False,
        "验证分区、阈值来源或模拟标记不符",
    )
    if meta["stage"] == "mask-eval":
        checked = verify_validation(calibration, mask_part="val")
    else:
        # 显式使用只允许验证分区的回调入口，避免复核器转入测试分支。
        checked = verify_validation(calibration, on_logo_val=lambda *_: None)
    _check(
        checked["metrics_sha256"] == hash_file(path)
        and canonical_json(read_json(path)) == canonical_json(report),
        "复核期间验证记录变化",
    )
    return report, checked


def audit_benchmark(ref, *, formal=False):
    folder, meta = _record(ref, ("football-bench",))
    config = read_yaml(folder / CONFIG_FILE)
    _check(
        config["part"] == "val"
        and all(config[k] == meta["inputs"][k] for k in ("model", "calibration")),
        "只接受同源验证测速",
    )
    report, checked = validation(config["model"], config["calibration"])
    bench = verify_bench(ref, formal=formal)
    item = bench_compare.Evidence(bench, report, checked, meta)
    item.check()
    return folder, item


def read(ref, *, formal=False):
    folder, meta = _record(ref, ("football-bench", bench_profile.STAGE))
    if meta["stage"] == "football-bench":
        return audit_benchmark(ref, formal=formal)[1]
    source, item = audit_benchmark(meta["inputs"]["benchmark"], formal=formal)
    _check(meta["dataset"] == item.metadata["dataset"], "资源与测速归属不同")
    profile = bench_profile.verify_profile(item.bench, source, folder, meta)
    return replace(item, profile=profile)


@click.command()
@click.argument("refs", required=True, nargs=-1)
@click.option("--formal", is_flag=True, help="逐项执行已登记的版本、CUDA 及遍历次数检查。")
@click.option("--strict", is_flag=True, help="要求证据完整且只形成一张表。")
@click.option(
    "--overhead", is_flag=True, help="同模型采样开销对照，依次传入关闭、开启两份资源运行。"
)
@click.option("--format", "format_", type=click.Choice(["json", "markdown"]), default="json")
def main(refs, formal, strict, overhead, format_):
    """按传入顺序对比完整 football-bench 或 football-profile 引用。只读，不执行推理。"""
    try:
        with diagnostics_to_stderr():
            records = [read(ref, formal=formal) for ref in refs]
            result = bench_compare.compare(records, strict=strict, overhead=overhead)
            text = canonical_json(result) if format_ == "json" else bench_compare.markdown(result)
    except (
        PitchsideError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        ImportError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(text)


if __name__ == "__main__":
    main()

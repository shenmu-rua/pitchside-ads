"""独立资源运行。默认不轮询传感器，原先的单模型测速命令保持原样。"""

import click
from compare_football_bench import audit_benchmark, validation

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.common.logs import setup_logging
from pitchside_ads.football import bench, bench_profile


def measure(model, calibration, *, warmup=15, passes=None, sample_ms=0):
    report, checked = validation(model, calibration)
    if not checked["archived_hashes"]:
        raise ConfigError("缺少原始逐帧摘要，不启动新的硬件对照测量")
    if passes is None:
        passes = 3 if report["task"] == "segment" else 10

    def run():
        return bench.benchmark_football(model, calibration, warmup=warmup, passes=passes)

    raw, runtime, rows = bench_profile.observe(run, device=checked["device"], sample_ms=sample_ms)
    folder, item = audit_benchmark(raw["ref"])
    if canonical_json(item.verified) != canonical_json(checked) or item.bench["model"] != model:
        raise ConfigError("测量前后模型或验证来源发生变化")
    return bench_profile.save(item.bench, folder, runtime, rows)


@click.command()
@click.argument("model")
@click.option("--calibration", required=True, help="同模型的完整 mask-eval 或 obb-eval 验证引用。")
@click.option("--warmup", type=click.IntRange(min=1), default=15, show_default=True)
@click.option("--passes", type=click.IntRange(min=1), help="默认分割 3 遍，标志 10 遍。")
@click.option(
    "--sample-ms",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="资源轮询间隔毫秒，0 表示关闭。",
)
def main(model, calibration, warmup, passes, sample_ms):
    """执行 MODEL 的原验证测速，并另外归档本次硬件条件和可选资源采样。"""
    setup_logging()
    try:
        with diagnostics_to_stderr():
            profile = measure(model, calibration, warmup=warmup, passes=passes, sample_ms=sample_ms)
    except (
        PitchsideError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        ImportError,
        RuntimeError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json({"ok": True, **profile}))


if __name__ == "__main__":
    main()

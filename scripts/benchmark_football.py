"""验证分区测速，不修改权重、阈值和正式测试凭据。"""

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.common.logs import setup_logging
from pitchside_ads.football.bench import benchmark_football


@click.command()
@click.argument("model")
@click.option("--calibration", required=True, help="同模型的原图分割或四角点验证引用。")
@click.option("--warmup", type=click.IntRange(min=1), default=15, show_default=True)
@click.option("--passes", type=click.IntRange(min=1), default=3, show_default=True)
def main(model, calibration, warmup, passes):
    """在验证分区按固定顺序测 MODEL 的单张图片解码至 CPU 几何输出耗时。"""
    setup_logging()
    try:
        with diagnostics_to_stderr():
            result = benchmark_football(model, calibration, warmup=warmup, passes=passes)
    except (PitchsideError, OSError, ValueError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

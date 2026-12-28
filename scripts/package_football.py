"""打包由本机训练且验证通过的模型。原模型卡及生产别名保持不变。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.football.bundle import pack


@click.command()
@click.argument("model")
@click.option("--calibration", required=True, help="该模型的专项验证完整引用。")
@click.option(
    "--output",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="新建目录，不覆盖旧输出。",
)
@click.option(
    "--choice",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="另核对已提交的选模 JSON。",
)
def main(model, calibration, output, choice):
    """将 MODEL 打包为独立校准卡、权重、验证参数和校验清单。"""
    try:
        result = pack(model, calibration, output, choice=choice)
    except (PitchsideError, OSError, ValueError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

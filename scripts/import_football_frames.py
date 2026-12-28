"""从本地比赛视频采集待标注帧。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.football.registry import STAGES


@click.command()
@click.argument("source", type=click.Path(path_type=Path))
@click.argument("dataset")
@click.argument("match")
@click.option("--sample-fps", type=float)
@click.option("--max-duration-ms", type=int)
@click.option("--max-candidates", type=int)
@click.option("--min-sharpness", type=float)
@click.option("--min-brightness", type=float)
@click.option("--max-brightness", type=float)
@click.option("--max-hamming", type=int)
@click.option("--max-color-mae", type=float)
def main(source: Path, dataset: str, match: str, **params) -> None:
    """仅导入本地开发比赛，创建全新比赛目录。"""
    try:
        given = {k: v for k, v in params.items() if v is not None}
        options = STAGES.check_params("frame-import", given, where="frame-import")
        result = STAGES.get("frame-import")(**options)(source, dataset, match)
    except PitchsideError as exc:
        raise click.ClickException(exc.message) from None
    click.echo(
        f"{result['candidates']} 张候选，保留 {result['kept']} 张。输出 {result['folder']}，证据 {result['run']}"
    )


if __name__ == "__main__":
    main()

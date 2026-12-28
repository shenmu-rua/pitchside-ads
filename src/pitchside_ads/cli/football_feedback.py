"""从获准的本地训练比赛报告创建待标池。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.football.feedback import collect_feedback


@click.command()
@click.argument(
    "reports",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--approval", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option("--target", required=True, type=click.Path(path_type=Path))
@click.option("--all-frames", is_flag=True, help="同时提取获准录像中其他未标注的原始帧。")
def main(reports, approval, target, all_frames):
    """复核排除项进入待标池，不会自动写人工标签。"""
    try:
        result = collect_feedback(reports, approval, target, all_frames=all_frames)
    except (PitchsideError, OSError) as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"待标图片 {result['samples']} 张，排除记录 {result['events']} 条")
    click.echo(f"pool_sha256={result['pool_sha256']}")


if __name__ == "__main__":
    main()

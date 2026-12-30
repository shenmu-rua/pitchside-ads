"""核对原片逐帧 PTS、断档与曝光报告，不自动认定整场和计时准确率。"""

import json
from pathlib import Path

import click

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.file_timing import audit_recording


@click.command()
@click.option("--video", type=click.Path(path_type=Path), required=True)
@click.option("--bundle", type=click.Path(path_type=Path), required=True)
@click.option("--manifest-sha256", required=True)
@click.option("--video-id", required=True)
@click.option("--max-gap-ms", type=click.IntRange(min=1), required=True)
def main(**options):
    """用本机 ffprobe 解码原片的第一路视频并复算曝光报告。"""
    try:
        click.echo(json.dumps(audit_recording(**options), ensure_ascii=False, sort_keys=True))
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()

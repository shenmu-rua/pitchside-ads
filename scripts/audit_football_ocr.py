"""按已核验的真实录像报告独立复读广告栏文字。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.football.ocr_audit import audit_text


@click.command()
@click.option("--bundle", type=click.Path(path_type=Path), required=True)
@click.option("--manifest-sha256", required=True)
@click.option("--video", type=click.Path(path_type=Path), required=True)
@click.option("--gallery", type=click.Path(path_type=Path), required=True)
@click.option("--weights", type=click.Path(path_type=Path), required=True)
@click.option("--target", type=click.Path(path_type=Path), required=True)
def main(**options):
    """按原包参数独立比对 OCR 文字，只写新诊断目录。"""
    try:
        digest = audit_text(**options)
    except (PitchsideError, ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"text_sha256={digest}")


if __name__ == "__main__":
    main()

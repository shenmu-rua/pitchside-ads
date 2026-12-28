"""多来源合并审计。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.manifest import read_split


@click.command()
@click.argument("source", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--audit", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--split", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def main(source: Path, audit: Path, split: Path | None):
    """核验比赛分区、类计数和原始来源并写出独立审计文件。"""
    try:
        merged = READERS.get("football_merge")(source)
        merged.save_audit(audit, split=read_split(split) if split is not None else None)
    except (PitchsideError, OSError, ValueError, KeyError, TypeError) as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"已核对 {len(merged.samples)} 张，审计文件 {audit}")


if __name__ == "__main__":
    main()

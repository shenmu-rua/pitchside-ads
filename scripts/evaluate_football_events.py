"""离线事件研究工具。"""

from __future__ import annotations

import json
from pathlib import Path

import click

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.event_audit import audit_events, inspect_truth, positive_coverage


@click.group()
def main():
    """只读检查 G33/D07/Q07/Q08 研究输入与结果。"""


@main.command()
@click.option("--truth", type=click.Path(path_type=Path), required=True)
def inspect(truth):
    try:
        click.echo(json.dumps(inspect_truth(truth), ensure_ascii=False, sort_keys=True))
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command()
@click.option("--bundle", type=click.Path(path_type=Path), required=True)
@click.option("--truth", type=click.Path(path_type=Path), required=True)
@click.option("--manifest-sha256", required=True)
def coverage(**options):
    """按品牌对照报告修订与已标注正例，输出漏计区间。"""
    try:
        click.echo(json.dumps(positive_coverage(**options), ensure_ascii=False, sort_keys=True))
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command()
@click.option("--bundle", "bundles", type=click.Path(path_type=Path), multiple=True, required=True)
@click.option("--truth", type=click.Path(path_type=Path), required=True)
@click.option("--plan", type=click.Path(path_type=Path), required=True)
@click.option("--plan-sha256", required=True)
@click.option("--target", type=click.Path(path_type=Path), required=True)
@click.option("--verify-sha256")
def run(**options):
    try:
        pin = audit_events(**options)
        click.echo(pin)
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()

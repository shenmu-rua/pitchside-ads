"""对已授权足球画面进行独立的区域几何复核。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.football.regions import audit_regions


@click.command()
@click.option(
    "--bundle", type=click.Path(path_type=Path), required=True, help="本机已解压的足球核验目录。"
)
@click.option("--manifest-sha256", required=True, help="独立保管的原核验包 SHA256SUMS 摘要。")
@click.option("--authorization-ref", required=True, help="已授权足球画面的许可记录编号。")
@click.option(
    "--rules", type=click.Path(path_type=Path), required=True, help="本地版本化画面多边形规则。"
)
@click.option(
    "--target",
    type=click.Path(path_type=Path),
    required=True,
    help="原包外的新目录，复核时给出旧结果目录。",
)
@click.option("--verify-sha256", help="提供上次保存的 regions.json 摘要，只读重算并比对。")
def main(**options):
    """按原帧与原时间区间测量，不变更曝光报告或签认。"""
    try:
        pin = audit_regions(**options)
    except PitchsideError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("区域几何复算一致" if options["verify_sha256"] else "已生成独立区域诊断")
    click.echo(f"regions_sha256={pin}")


if __name__ == "__main__":
    main()

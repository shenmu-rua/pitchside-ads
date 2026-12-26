"""只对来源可信的本地模型包运行单图推理。"""

from pathlib import Path

import click

from odplatform.common.diagnostics import diagnostics_to_stderr
from odplatform.common.errors import OdpError
from odplatform.common.fingerprint import canonical_json
from odplatform.football.single import predict_image


@click.command()
@click.argument("bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--output",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="新建结果目录，已有路径不会覆盖。",
)
@click.option(
    "--choice",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="可选的独立选模记录。",
)
@click.option("--device", default="cpu", show_default=True, help="cpu 或本机单张显卡编号。")
def main(bundle, image, output, choice, device):
    """用可信 BUNDLE 预测 IMAGE。栏面用转播整帧，标志模型用已裁出的栏面图。"""
    try:
        with diagnostics_to_stderr():
            result = predict_image(bundle, image, output, device=device, choice=choice)
    except (OdpError, OSError, ValueError, ImportError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

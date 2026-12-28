"""只对来源可信的本地模型包运行单图推理。"""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.football.single import predict_image


@contextmanager
def _offline_backend():
    """仅用于独立单线程命令，在后端首次导入前关闭联网和自动安装，隔离用户配置。"""
    with TemporaryDirectory(prefix="football-predict-") as temp:
        local = {
            "YOLO_OFFLINE": "true",
            "YOLO_AUTOINSTALL": "false",
            "YOLO_CONFIG_DIR": temp,
            "MPLCONFIGDIR": temp,
        }
        previous = {key: os.environ.get(key) for key in local}
        try:
            os.environ.update(local)
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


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
        with diagnostics_to_stderr(), _offline_backend():
            result = predict_image(bundle, image, output, device=device, choice=choice)
    except (PitchsideError, OSError, ValueError, ImportError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

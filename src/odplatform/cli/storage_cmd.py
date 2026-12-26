"""odp storage 离线容量审查与训练输入归档。"""

import json

import click

from odplatform.storage import inputs


def _display(result):
    click.echo(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


@click.group()
def storage():
    """分析工作区容量，保存可独立还原的输入副本。"""


@storage.command()
@click.argument("ref", metavar="数据集@版本")
@click.option("--run", "ids", multiple=True, required=True, help="完整训练编号，每个运行指定一次。")
@click.option("--details", is_flag=True, help="列出逐文件摘要和元数据。")
@click.option("--apply", metavar="SHA256", help="明确应用本次预览的清单摘要。")
def archive(ref, ids, details, apply):
    """仅归档与锁定发布版一致的训练 PNG。默认只读预览。"""
    _display(inputs.archive(ref, ids, apply=apply, details=details))


@storage.command()
@click.argument("sha256")
def verify(sha256):
    """独立校验归档清单及每个对象的字节数和摘要。"""
    _display(inputs.verify(sha256))


@storage.command()
@click.argument("sha256")
@click.option("--apply", is_flag=True, help="将缺失的输入恢复至原位置。")
def restore(sha256, apply):
    """预检可恢复的文件与所需空间。现有文件绝不覆盖。"""
    _display(inputs.restore(sha256, apply=apply))

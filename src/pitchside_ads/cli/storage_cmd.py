"""pitchside storage 离线容量审查与训练输入归档。"""

import json

import click

from pitchside_ads.storage import inputs, policy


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


@storage.command()
@click.option("--dataset", help="仅统计此数据集。")
def usage(dataset):
    """按数据集和阶段统计运行目录的逻辑字节数，列出待核验输入。"""
    _display(policy.usage(dataset))


@storage.command()
@click.argument("ref", metavar="数据集@版本")
@click.option("--copies", type=click.IntRange(1, 256), default=1, show_default=True)
@click.option("--train-val", is_flag=True, help="只统计使用训练和验证副本的临时训练器。")
@click.option("--reserve-mib", type=click.IntRange(min=0), default=64, show_default=True)
def preflight(ref, copies, train_val, reserve_mib):
    """估算新增副本的空间需求，未计入权重、追踪和框架缓存。"""
    result = policy.preflight(ref, copies=copies, train_val=train_val, reserve_mib=reserve_mib)
    _display(result)
    if result["shortfall_bytes"]:
        raise click.ClickException("空间不足，请减少副本数或释放空间")


@storage.command()
@click.argument("ref", metavar="数据集@版本")
@click.option("--metric", required=True, help="模型卡指标全名。")
@click.option(
    "--keep",
    required=True,
    type=click.IntRange(min=1),
    help="每组至少保留的数量，临界并列全部保留。",
)
@click.option("--lower", is_flag=True, help="指标越小越好。")
@click.option("--allow", multiple=True, help="允许回收的完整运行编号，逐项审核后指定。")
@click.option("--protect", multiple=True, help="额外保护的完整运行编号，含外部论文引用。")
@click.option("--apply", metavar="SHA256", help="必须与指定 --allow 后的预览摘要相同。")
def retain(ref, metric, keep, lower, allow, protect, apply):
    """预览可选保留策略。显式批准的整次运行仅移至回收区。"""
    _display(
        policy.retain(ref, metric, keep, lower=lower, allow=allow, protect=protect, apply=apply)
    )

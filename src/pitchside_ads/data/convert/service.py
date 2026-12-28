"""转换服务：读取 → 统一表示 → 写出（pitchside data convert），以及生成数据集配置初稿（pitchside data new）。

转换结果写在 data/processed/<数据集>/ 下：样本清单 manifest.jsonl，目标格式在 convert/<格式>/。
命令行只负责解析参数和输出，读哪个目录、用哪个读取器和写出器、结果放哪里，都在这里。
"""

from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_text, link_or_copy, replace_dir
from pitchside_ads.common.paths import (
    dataset_config_path,
    get_workspace,
    processed_dir,
    raw_source_dir,
)
from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.core.config import DatasetConfig
from pitchside_ads.data.core.manifest import MANIFEST, write_manifest
from pitchside_ads.data.core.model import STATUSES, Sample, SourceData
from pitchside_ads.data.core.origin import own_split
from pitchside_ads.data.core.tasks import TASK_TEXT, guess_task

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConvertResult:
    """一次转换的结果。

    Attributes:
        source_format: 原始数据的格式。
        target_format: 写出的格式。
        statuses: 各标注状态的样本数，按“已标注、无目标、未标注”的顺序。
        classes: 各类别的目标数，类别表里的在前，表外的（如果有）在后。
        manifest: 样本清单的路径。
        output: 目标格式的输出目录。
        notes: 写出时丢弃了哪些信息的说明。
    """

    source_format: str
    target_format: str
    statuses: dict[str, int]
    classes: dict[str, int]
    manifest: Path
    output: Path
    notes: list[str]

    @property
    def samples(self) -> int:
        """样本总数。"""
        return sum(self.statuses.values())


def read_source(cfg: DatasetConfig) -> SourceData:
    """按数据集配置读取原始数据，得到统一表示。

    配置写了 detect 时，不检测的类别在这里就去掉：后面的质检、划分、导出看到的都是同一份数据，不用各自再过滤。

    Raises:
        NotRegisteredError: 配置里的格式名没有对应的读取器（提示相近的名字）。
        ConfigError: 原始数据目录不存在。
        AnnotationError、ImageReadError: 原始数据有问题。
    """
    reader = READERS.get(cfg.source.format)
    source = reader(source_dir(cfg), missing_label=cfg.source.missing_label)
    samples = [drop_ignored(s, cfg.ignored) for s in source.samples]
    if source.files is None:
        return replace(source, samples=samples)
    return SourceData(_gather(source.files, processed_dir(cfg.name) / "source"), samples)


def drop_ignored(sample: Sample, ignored: tuple[str, ...]) -> Sample:
    """去掉样本里不检测的类别；没有要去掉的目标时原样返回。

    一张已标注的图，去掉之后一个目标都不剩，就是“无目标”：人看过这张图，里面确实没有要检测的东西，可以当负样本。
    这和清洗不一样：清洗去掉的是不可信的标注，去光了只能算“未标注”。
    """
    objects = tuple(o for o in sample.objects if o.cls not in ignored)
    if len(objects) == len(sample.objects):
        return sample
    return replace(sample, objects=objects, status="labeled" if objects else "no_objects")


def source_dir(cfg: DatasetConfig) -> Path:
    """数据集的原始数据目录。

    Raises:
        ConfigError: source.dir 不合法，或者目录不存在。
    """
    src = raw_source_dir(cfg.source.dir)
    if not src.is_dir():
        where = src.relative_to(get_workspace()).as_posix()
        raise ConfigError(
            f"数据集 {cfg.name} 的原始数据目录不存在：{where}",
            hint=f"把原始数据放进 {where}（里面怎么摆都可以），或者修改数据集配置里的 source.dir",
        )
    return src


def _gather(files: dict[str, Path], out: Path) -> Path:
    """图片散在各处时，按样本身份整理进一个目录，后面的步骤照常用 images / s.id 找图片。

    优先用硬链接：不占第二份空间，也不动原始数据。
    """
    tmp = out.with_name(".source.tmp")  # 和转换输出一样：先写临时目录，写完再整体替换
    if tmp.exists():
        shutil.rmtree(tmp)
    for sample_id, path in files.items():
        link_or_copy(path, tmp / sample_id)
    replace_dir(tmp, out)
    return out


def convert_dataset(cfg: DatasetConfig, target: str) -> ConvertResult:
    """读取数据集，写出样本清单和目标格式。

    Args:
        cfg: 数据集配置。
        target: 目标格式，写出器的名字。

    Raises:
        NotRegisteredError: 没有这个写出器（先检查它，名字写错时不必白读一遍数据）。
        以及 read_source 的各种错误。
    """
    writer = WRITERS.get(target)
    source = read_source(cfg)
    root = processed_dir(cfg.name)
    manifest = root / MANIFEST
    write_manifest(manifest, source.samples)

    output = root / "convert" / target
    tmp = output.with_name(f".{target}.tmp")  # 先写进临时目录，写完再整体替换旧的输出
    if tmp.exists():
        shutil.rmtree(tmp)  # 上次被中断留下的半成品
    notes = writer(source.samples, tmp, classes=cfg.classes, images=source.images, task=cfg.task)
    replace_dir(tmp, output)

    statuses = Counter(s.status for s in source.samples)
    classes = Counter(o.cls for s in source.samples for o in s.objects)
    ordered = [c for c in cfg.classes if c in classes] + sorted(set(classes) - set(cfg.classes))
    return ConvertResult(
        source_format=cfg.source.format,
        target_format=target,
        statuses={k: statuses[k] for k in STATUSES},
        classes={c: classes[c] for c in ordered},
        manifest=manifest,
        output=output,
        notes=notes,
    )


CONFIG_TEMPLATE = """\
# 数据集 {name} 的配置：由 pitchside data new 生成的初稿，确认无误后提交进 git。
# 这是人写的文件：程序只读，不会改写它。
name: {name}
{task_line}source:
  format: {fmt}  # 可选的格式：{formats}
  dir: {source}  # 原始数据目录，相对 data/raw/
  missing_label: unlabeled  # 没有标注文件的图片：unlabeled（未标注）或 no_objects（确认无目标）
# 类别表：顺序就是类别编号（第一个是 0）。{classes_note}
classes: {classes}
# 只检测其中几类时写 detect，编号按这里的顺序重新排；不写就是上面的全部，例如：
# detect: [helmet]
# 画框时显示的名字，可以只写一部分，例如：
# display_names: {{helmet: 已戴安全帽, head: 未戴安全帽}}
{split_lines}"""


@dataclass(frozen=True)
class NewConfigResult:
    """生成配置初稿的结果。

    Attributes:
        path: 配置文件的路径。
        created: 是否新建了文件；文件已经存在时为 False（不覆盖）。
        classes: 从原始数据里统计出的类别，按目标数从多到少；原始数据还没就位时为空。
    """

    path: Path
    created: bool
    classes: list[str]


def new_dataset_config(name: str, fmt: str, *, source: str | None = None) -> NewConfigResult:
    """为数据集 name 生成一份配置初稿；已有的文件一律不覆盖。

    原始数据已经放进 data/raw/<source>/ 时，顺便读一遍，统计出类别表（按目标数从多到少，同样多的按名字），
    省得手抄类别名。人写的配置是人的文件：程序只生成初稿，以后不再改写它。

    Args:
        name: 数据集名。
        fmt: 原始数据的格式（读取器的名字）。
        source: 原始数据目录，相对 data/raw/；不写时与数据集同名。

    Raises:
        InvalidNameError: 数据集名不合法。
        NotRegisteredError: 没有这个格式的读取器（提示相近的名字）。
        ConfigError: source 不是 data/raw/ 下的相对路径。
    """
    path = dataset_config_path(name)
    if path.exists():
        return NewConfigResult(path, created=False, classes=[])
    reader = READERS.get(fmt)
    source = source or name
    src = raw_source_dir(source)
    classes: list[str] = []
    task_line = split_lines = ""
    if src.is_dir():
        samples = reader(src).samples
        task = guess_task(samples)
        if task != "detect":  # 检测是默认值，不写进配置
            task_line = f"task: {task}  # {TASK_TEXT[task]}：从标注内容猜的，请确认\n"
            logger.info("标注看起来是%s（%s），已写进配置的 task，请确认", TASK_TEXT[task], task)
        own = own_split(s.id for s in samples)
        if own:  # 下载时就分好的数据：默认沿用，测试集才能和别人的结果比
            sizes = "、".join(f"{part} {n} 张" for part, n in own.items())
            split_lines = (
                f"# 数据自带划分（{sizes}），沿用它；想重新划分，删掉下面这一行\n"
                "split: {method: preset}\n"
            )
            logger.info("数据自带划分（%s），已写进配置的 split", sizes)
        counts = Counter(o.cls for s in samples for o in s.objects)
        classes = sorted(counts, key=lambda c: (-counts[c], c))
    note = (
        "下面是从原始数据里统计出来的，按目标数从多到少排列，请确认顺序。"
        if classes
        else (f"原始数据还没有放进 data/raw/{source}/，请手动填写。")
    )
    atomic_write_text(
        path,
        CONFIG_TEMPLATE.format(
            name=name,
            fmt=fmt,
            formats="、".join(READERS.names()),
            source=source,
            task_line=task_line,
            classes_note=note,
            classes=json.dumps(classes, ensure_ascii=False),  # JSON 的列表写法也是合法的 YAML
            split_lines=split_lines,
        ),
    )
    return NewConfigResult(path, created=True, classes=classes)

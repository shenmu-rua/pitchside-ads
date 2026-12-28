"""数据集配置 configs/datasets/<名称>.yaml（ADR 0013）。

人写、进 git、程序只读。格式、原始数据目录、类别表都写在这里，不靠命令行参数一遍遍地敲：

    name: helmet
    task: detect              # 可以不写：detect、segment、obb、pose，决定写出哪种训练格式
    source:
      format: voc             # 读取器的名字
      dir: helmet             # 相对 data/raw/
      missing_label: unlabeled  # 没有标注文件的图片怎么解释：unlabeled 或 no_objects
    classes: [helmet, head]   # 标注里有哪些类别；顺序就是类别编号：helmet=0，head=1
    detect: [helmet]          # 可选：只检测其中几类，编号按这里的顺序重新排；不写就是全部
    display_names: {helmet: 已戴安全帽, head: 未戴安全帽}
    split:                    # 可以不写，全部取默认值
      method: hash            # 划分方法的名字
      params: {ratios: [0.8, 0.1, 0.1]}   # 方法的参数：按方法的函数签名校验（在划分子包里）
      min_per_class: 5        # 某一份里某类目标少于这个数时告警
      freeze_from: 3f9a1c2b7e4d   # 可选：沿用这个版本的测试集（冻结测试集）
      max_background: 0.2     # 可选：train 里无目标的图片最多占两成；不写不限制
    checks:                   # 可省略，执行默认检查；标明需显式启用的扩展单独写入
      boxes: {params: {min_size: 2}}
      duplicates: {enabled: false, reason: 相邻帧本来就很像}
    clean:                    # 各建议动作对哪些问题代码执行；不写时一律不清洗
      drop_sample: [unreadable]
      clip_box: [out_of_bounds]

错误信息写清“文件 › 字段”的位置和改法；写错的字段名会提示最相近的正确写法。
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.paths import dataset_config_path, get_workspace
from pitchside_ads.data.core.tasks import TASKS

# 顶层允许的字段
TOP_KEYS = (
    "name",
    "task",
    "source",
    "classes",
    "detect",
    "display_names",
    "split",
    "checks",
    "clean",
)
SOURCE_KEYS = ("format", "dir", "missing_label")  # source 段允许的字段
# split 段允许的字段
SPLIT_KEYS = ("method", "params", "min_per_class", "freeze_from", "max_background")
CLEAN_KEYS = ("drop_sample", "drop_object", "clip_box")  # clean 段允许的字段：三种建议动作
MISSING_LABEL = ("unlabeled", "no_objects")  # 缺少标注文件时的两种解释
MAX_SHOWN = 10  # 提示里最多列出几个可选的名字：几十个类别全列出来，反而看不到重点


@dataclass(frozen=True)
class SourceConfig:
    """原始数据从哪来。

    Attributes:
        format: 读取器的名字，例如 "voc"。这里不检查有没有这个读取器：按名字查表时会检查，并提示相近的名字。
        dir: 原始数据目录，相对 data/raw/。
        missing_label: 没有标注文件的图片算“未标注”（unlabeled）还是“无目标”（no_objects）。
    """

    format: str
    dir: str
    missing_label: str = "unlabeled"


@dataclass(frozen=True)
class SplitConfig:
    """怎样划分。

    Attributes:
        method: 划分方法的名字，默认 "hash"。这里不检查方法存不存在、参数对不对：按名字查表时会按函数签名检查。
        params: 方法的参数，没写的取函数签名里的默认值。
        min_per_class: 某一份里某类目标少于这个数时告警。
        freeze_from: 冻结测试集：沿用这个版本（编号或编号的前几位）的测试集；不冻结时为 None。
        max_background: train 里无目标的图片最多占多大比例（0～1，不含 1）；不限制时为 None。val、test 不受影响。
    """

    method: str = "hash"
    params: dict[str, Any] = field(default_factory=dict)
    min_per_class: int = 5
    freeze_from: str | None = None
    max_background: float | None = None


@dataclass(frozen=True)
class DatasetConfig:
    """一个数据集的配置。

    Attributes:
        name: 数据集名，与配置文件名一致。
        source: 原始数据从哪来。
        classes: 要检测的类别，顺序就是类别编号：写了 detect 时就是 detect，没写时是配置里 classes 的全部。
            质检、划分、导出、训练、评估都只读这一项，不需要知道有没有写 detect。
        display_names: 类别的显示名（画框时用），可以只写一部分。
        split: 怎样划分。
        checks: checks 段原样保存（名字 → {enabled, params, reason}）；不写时为 None，表示全部启用。
            名字和参数在质检子包里按注册表检查（core 不认识具体的检查项）。
        clean: 建议动作 → 对哪些问题代码执行；不写时为空，一律不清洗。
        where: 配置文件相对工作区的位置，出错时告诉用户是哪个文件。
        task: 任务类型，TASKS 之一；不写时是 detect。
        ignored: 标注里有、但不检测的类别（在 classes 里、不在 detect 里）；没写 detect 时为空。
    """

    name: str
    source: SourceConfig
    classes: tuple[str, ...]
    display_names: dict[str, str] = field(default_factory=dict)
    split: SplitConfig = field(default_factory=SplitConfig)
    checks: dict[str, Any] | None = None
    clean: dict[str, tuple[str, ...]] = field(default_factory=dict)
    where: str = ""
    task: str = "detect"
    ignored: tuple[str, ...] = ()


def load_dataset_config(name: str) -> DatasetConfig:
    """读取并校验数据集 name 的配置。

    Raises:
        InvalidNameError: 数据集名不合法。
        ConfigError: 配置文件不存在，或者内容不对（错误信息里写明文件、字段和改法）。
    """
    path = dataset_config_path(name)
    where = path.relative_to(get_workspace()).as_posix()
    if not path.is_file():
        raise ConfigError(
            f"找不到数据集 {name} 的配置：{where}",
            hint=f"先执行 pitchside data new {name} --format <格式> 生成初稿，确认后再用",
        )
    return parse_dataset_config(read_yaml(path), name=name, where=where)


def parse_dataset_config(data: dict[str, Any], *, name: str, where: str) -> DatasetConfig:
    """校验配置内容并转成 DatasetConfig。和文件读写分开，测试时可以直接传字典。

    Args:
        data: read_yaml 读出的字典。
        name: 期望的数据集名（来自文件名）。
        where: 配置文件的位置，用在错误信息里。

    Raises:
        ConfigError: 内容不对。
    """
    check_keys(data, TOP_KEYS, where, "")
    for key in ("name", "source", "classes"):
        if key not in data:
            raise _error(where, key, "缺少这一项", f"加上 {key}")
    if data["name"] != name:
        raise _error(
            where, "name", f"写的是“{data['name']}”，与文件名“{name}”不一致", f"改成 {name}"
        )

    task = data.get("task", "detect")
    if task not in TASKS:
        raise _error(where, "task", f"“{task}”不是可选的值", _suggest(task, TASKS))

    source = data["source"]
    if not isinstance(source, dict):
        raise _error(where, "source", "应当是一组字段", "写成 format、dir 两个子字段")
    check_keys(source, SOURCE_KEYS, where, "source.")
    for key in ("format", "dir"):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise _error(where, f"source.{key}", "缺少这一项，或者不是文字", f"加上 source.{key}")
    missing = source.get("missing_label", "unlabeled")
    if missing not in MISSING_LABEL:
        raise _error(
            where,
            "source.missing_label",
            f"“{missing}”不是可选的值",
            _suggest(missing, MISSING_LABEL),
        )

    classes = _class_names(data["classes"], where, "classes")
    detect = _class_names(data["detect"], where, "detect") if "detect" in data else classes
    for cls in detect:
        if cls not in classes:
            raise _error(where, "detect", f"classes 里没有“{cls}”", _suggest(cls, tuple(classes)))

    display = data.get("display_names") or {}
    if not isinstance(display, dict):
        raise _error(
            where, "display_names", "应当是“类别名: 显示名”的映射", "写成 {helmet: 已戴安全帽}"
        )
    unknown = sorted(set(display) - set(classes))
    if unknown:
        raise _error(
            where,
            "display_names",
            f"类别表里没有：{'、'.join(map(str, unknown))}",
            "先在 classes 里加上，或者删掉这几项",
        )

    return DatasetConfig(
        name=name,
        source=SourceConfig(source["format"].strip(), source["dir"].strip(), missing),
        classes=tuple(detect),
        display_names={str(k): str(v) for k, v in display.items() if k in detect},
        split=_parse_split(data.get("split"), where),
        checks=_parse_checks(data.get("checks"), where),
        clean=_parse_clean(data.get("clean"), where),
        where=where,
        task=task,
        ignored=tuple(c for c in classes if c not in detect),
    )


def _class_names(value: Any, where: str, field_name: str) -> list[str]:
    """类别名的列表：非空、都是文字、不重复。空列表是错误：它可能是忘了填，不能当成“全部”。"""
    if not isinstance(value, list) or not value:
        raise _error(where, field_name, "应当是非空的列表", "写成 [helmet, head] 这样的列表")
    if not all(isinstance(c, str) and c.strip() for c in value):
        raise _error(where, field_name, "每个类别名都必须是非空的文字", "数字类别名要加引号")
    duplicated = sorted({c for c in value if value.count(c) > 1})
    if duplicated:
        raise _error(where, field_name, f"类别名重复：{'、'.join(duplicated)}", "每个类别只写一次")
    return value


def _parse_checks(checks: Any, where: str) -> dict[str, Any] | None:
    """checks 段只检查形状：一组“名字 → 字段”的映射。名字与参数由质检子包按注册表检查。"""
    if checks is None:
        return None
    if not isinstance(checks, dict) or not all(
        v is None or isinstance(v, dict) for v in checks.values()
    ):
        raise _error(
            where,
            "checks",
            "应当是“检查项名: {params: …}”的映射",
            "例如 boxes: {params: {min_size: 2}}",
        )
    return {str(k): dict(v or {}) for k, v in checks.items()}


def _parse_clean(clean: Any, where: str) -> dict[str, tuple[str, ...]]:
    """clean 段：建议动作 → 问题代码的列表。问题代码由质检子包核对。"""
    if clean is None:
        return {}
    if not isinstance(clean, dict):
        raise _error(
            where, "clean", "应当是“建议动作: [问题代码]”的映射", "例如 drop_sample: [unreadable]"
        )
    check_keys(clean, CLEAN_KEYS, where, "clean.")
    result = {}
    for action, codes in clean.items():
        if not isinstance(codes, list) or not all(isinstance(c, str) for c in codes):
            raise _error(
                where, f"clean.{action}", "应当是问题代码的列表", "例如 [unreadable, duplicate]"
            )
        result[action] = tuple(codes)
    return result


def _parse_split(split: Any, where: str) -> SplitConfig:
    """校验 split 段；不写时全部取默认值。"""
    if split is None:
        return SplitConfig()
    if not isinstance(split, dict):
        raise _error(where, "split", "应当是一组字段", "写成 method、params 等子字段，或者整段不写")
    check_keys(split, SPLIT_KEYS, where, "split.")
    method = split.get("method", "hash")
    if not isinstance(method, str) or not method.strip():
        raise _error(where, "split.method", "应当是划分方法的名字", "例如 hash、group")
    params = split.get("params") or {}
    if not isinstance(params, dict):
        raise _error(
            where, "split.params", "应当是“参数名: 值”的映射", "例如 {ratios: [0.8, 0.1, 0.1]}"
        )
    least = split.get("min_per_class", 5)
    if isinstance(least, bool) or not isinstance(least, int) or least < 0:
        raise _error(
            where, "split.min_per_class", f"应当是不小于 0 的整数，实际是 {least!r}", "例如 5"
        )
    frozen = split.get("freeze_from")
    if frozen is not None and (not isinstance(frozen, str) or not frozen.strip()):
        raise _error(
            where,
            "split.freeze_from",
            "应当是版本编号",
            '写成带引号的编号，例如 "3f9a1c"：全是数字的编号不加引号，会被读成数字',
        )
    limit = split.get("max_background")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int | float) or not 0 <= limit < 1
    ):
        raise _error(
            where,
            "split.max_background",
            f"应当是 0～1 之间的数（不含 1），实际是 {limit!r}",
            "例如 0.2：train 里无目标的图片最多占两成",
        )
    return SplitConfig(
        method.strip(), dict(params), least, frozen.strip() if frozen else None, limit
    )


def check_keys(data: dict[str, Any], allowed: tuple[str, ...], where: str, prefix: str) -> None:
    """检查有没有不认识的字段；写错了就提示最相近的正确写法。"""
    for key in data:
        if key not in allowed:
            raise _error(where, f"{prefix}{key}", "不认识这个字段", _suggest(str(key), allowed))


def _suggest(value: str, choices: tuple[str, ...]) -> str:
    """给出相近的正确写法，并列出可选项；太多时只列前几个。"""
    close = difflib.get_close_matches(str(value), choices, n=1, cutoff=0.6)
    guess = f"是不是想写 {close[0]}？" if close else ""
    more = f"……共 {len(choices)} 个" if len(choices) > MAX_SHOWN else ""
    return f"{guess}可选的有：{'、'.join(choices[:MAX_SHOWN])}{more}"


def _error(where: str, field_name: str, message: str, hint: str) -> ConfigError:
    """统一的错误格式：“文件 › 字段：发生了什么”，外加改法。"""
    return ConfigError(f"{where} › {field_name}：{message}", hint=hint)

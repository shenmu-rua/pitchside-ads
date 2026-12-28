"""训练配方（ADR 0020）：configs/train/<名称>.yaml，分四段。

    dataset: helmet@latest             # 名称@版本编号；latest 表示最新版本，运行时锁定成完整的编号
    trainer: {name: ultralytics, params: {model: yolo11n.pt}}   # 平台校验
    framework: {epochs: 100, imgsz: 640}                        # 原样交给训练框架，平台不校验
    tracking: {mlflow: true, experiment: helmet}                # 平台校验

平台只管自己负责的三段。framework 段里是训练框架的参数，平台不知道也不需要知道它们的含义：
把框架的上百个参数抄进平台再校验一遍，框架一升级就过时了，这就是“太重”。写错了由训练器的预检让框架自己报。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.naming import check_name
from pitchside_ads.common.paths import get_workspace, recipe_path
from pitchside_ads.data.core.config import check_keys
from pitchside_ads.data.core.version import DatasetVersion, find_version, list_versions

SECTIONS = ("dataset", "trainer", "framework", "tracking")  # 配方的四段
TRAINER_KEYS = ("name", "params")
TRACKING_KEYS = ("mlflow", "experiment")
LATEST = "latest"  # 表示“最新版本”的写法


@dataclass(frozen=True)
class DatasetRef:
    """配方里写的数据集：名称和版本（版本编号的前几位，或者 latest）。"""

    name: str
    version: str = LATEST

    @classmethod
    def parse(cls, text: Any, *, where: str) -> DatasetRef:
        """解析“名称”“名称@latest”“名称@版本编号”。

        Raises:
            ConfigError: 不是文字，或者名称不合法。
        """
        if not isinstance(text, str) or not text.strip():
            raise ConfigError(
                f"{where} › dataset：应当是“数据集名@版本编号”",
                hint="例如 helmet@3f9a1c2b7e4d，或者 helmet@latest",
            )
        name, _, version = text.strip().partition("@")
        check_name(name, "数据集名")
        return cls(name, version.strip() or LATEST)

    def __str__(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass(frozen=True)
class Recipe:
    """一份训练配方。

    Attributes:
        name: 配方名（文件名去掉 .yaml）。
        dataset: 数据集与版本。
        trainer: 训练器的名字。
        trainer_params: 训练器的参数（按训练器的函数签名校验，在训练流程里做）。
        framework: 原样交给训练框架的参数。
        mlflow: 是否记录到本地 MLflow。
        experiment: MLflow 的实验名；不写时用数据集名。
        where: 配方文件相对工作区的位置，出错时告诉用户是哪个文件。
    """

    name: str
    dataset: DatasetRef
    trainer: str
    trainer_params: dict[str, Any] = field(default_factory=dict)
    framework: dict[str, Any] = field(default_factory=dict)
    mlflow: bool = True
    experiment: str = ""
    where: str = ""

    def to_dict(self) -> dict[str, Any]:
        """写成配方文件的四段结构（参数合并、保存实际生效的配置都基于它）。"""
        return {
            "dataset": str(self.dataset),
            "trainer": {"name": self.trainer, "params": dict(self.trainer_params)},
            "framework": dict(self.framework),
            "tracking": {"mlflow": self.mlflow, "experiment": self.experiment or self.dataset.name},
        }


def parse_recipe(data: Any, *, name: str, where: str) -> Recipe:
    """校验配方的内容，返回 Recipe。framework 段只检查它是一组“参数名: 值”，不看里面写了什么。

    Raises:
        ConfigError: 段名写错（提示相近的名字）、缺少 dataset 或 trainer、类型不对。
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{where}：配方应当是一组字段", hint=f"写 {'、'.join(SECTIONS)} 四段")
    check_keys(data, SECTIONS, where, "")
    for required in ("dataset", "trainer"):
        if required not in data:
            raise ConfigError(
                f"{where}：缺少 {required} 段",
                hint="参考 docs/requirements/D5-train.md 第 6 节的写法",
            )
    trainer = data["trainer"]
    if isinstance(trainer, str):  # 只写名字的简写：trainer: demo
        trainer = {"name": trainer}
    if not isinstance(trainer, dict) or not isinstance(trainer.get("name"), str):
        raise ConfigError(
            f"{where} › trainer：应当写明训练器的名字", hint="例如 trainer: {name: demo}"
        )
    check_keys(trainer, TRAINER_KEYS, where, "trainer.")
    params = trainer.get("params") or {}
    framework = data.get("framework") or {}
    tracking = data.get("tracking") or {}
    for section, value in (
        ("trainer.params", params),
        ("framework", framework),
        ("tracking", tracking),
    ):
        if not isinstance(value, dict):
            raise ConfigError(
                f"{where} › {section}：应当是“名字: 值”的映射", hint="例如 {epochs: 100}"
            )
    check_keys(tracking, TRACKING_KEYS, where, "tracking.")
    mlflow = tracking.get("mlflow", True)
    if not isinstance(mlflow, bool):
        raise ConfigError(
            f"{where} › tracking.mlflow：应当是 true 或 false", hint="不想记录到 MLflow 时写 false"
        )
    return Recipe(
        name=name,
        dataset=DatasetRef.parse(data["dataset"], where=where),
        trainer=trainer["name"].strip(),
        trainer_params=dict(params),
        framework=dict(framework),
        mlflow=mlflow,
        experiment=str(tracking.get("experiment") or ""),
        where=where,
    )


def load_recipe(name: str) -> Recipe:
    """读取 configs/train/<name>.yaml。

    Raises:
        ConfigError: 配方不存在（列出已有的配方），或者内容不合法。
    """
    path = recipe_path(name)
    where = path.relative_to(get_workspace()).as_posix()
    if not path.is_file():
        found = sorted(p.stem for p in path.parent.glob("*.yaml")) if path.parent.is_dir() else []
        hint = (
            f"已有的配方：{'、'.join(found)}"
            if found
            else f"在 {path.parent.relative_to(get_workspace()).as_posix()}/ 下新建 {name}.yaml"
        )
        raise ConfigError(f"找不到训练配方 {where}", hint=hint)
    return parse_recipe(read_yaml(path), name=name, where=where)


def resolve_dataset(ref: DatasetRef) -> DatasetVersion:
    """把配方里写的数据集锁定成一个具体的版本：latest 取最新的版本，否则按编号（前几位）查找。

    Raises:
        VersionNotFoundError: 这个数据集还没有版本，或者编号找不到。
    """
    if ref.version == LATEST:
        versions = list_versions(ref.name)
        if versions:
            return versions[0]
    return find_version(ref.name, "" if ref.version == LATEST else ref.version)

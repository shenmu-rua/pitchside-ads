"""训练器表 TRAINERS 与训练器约定（ADR 0021）。

训练流程不依赖某个具体的训练框架，只依赖“训练器”这个约定。约定只有三个方法：

    defaults()                       训练框架自己的默认参数：三层合并的最底层
    preflight(job) -> list[str]      训练前能发现的问题，一次全部返回；空列表表示可以开始
    train(job, out, on_epoch)        在 out 目录里训练，每一轮调用一次 on_epoch，返回 TrainResult

训练器是类，用 @TRAINERS.register 登记，可配置的参数写在 __init__ 的签名里（* 之后）。依赖第三方库的训练器
在方法内部才导入它，并用 requires 声明，缺了只有它不可用（ADR 0021，SRS IF-PLG-03）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pitchside_ads.common.registry import Registry, import_all
from pitchside_ads.data.core.version import DatasetVersion

TRAINERS = Registry("训练器")  # 流水线执行：训练的每一步前后衔接，出错就停


@dataclass(frozen=True)
class TrainJob:
    """训练器从平台拿到的东西。

    Attributes:
        version: 锁定的数据集版本。
        data_yaml: 训练用的 data.yaml。
        classes: 类别表，顺序就是类别编号。
        framework: 实际生效的训练框架参数（三层合并之后）。
        tracking_uri: 本地 MLflow 的地址；不记录时为 None。训练框架如果自己也会记 MLflow，就记进同一条。
    """

    version: DatasetVersion
    data_yaml: Path
    classes: tuple[str, ...]
    framework: dict[str, Any] = field(default_factory=dict)
    tracking_uri: str | None = None

    @property
    def task(self) -> str:
        """旧版数据未记录任务时按原检测格式处理。"""
        return self.version.info["settings"].get("task", "detect")


@dataclass(frozen=True)
class TrainResult:
    """一次训练的结果。

    Attributes:
        weights: 最好的那一轮的权重文件。
        metrics: 指标摘要，例如 {"mAP50": 0.91, "mAP50-95": 0.60}。
        arch: 模型架构，例如 "yolo11n"。
        task: 训练实际使用的任务类型。
        imgsz: 训练时的输入尺寸。
    """

    weights: Path
    metrics: dict[str, float]
    arch: str
    task: str = "detect"
    imgsz: int = 640


class Trainer(Protocol):
    """训练器约定：训练流程只认这三个方法，不认具体的框架。"""

    def defaults(self) -> dict[str, Any]:
        """训练框架自己的默认参数。"""
        ...

    def preflight(self, job: TrainJob) -> list[str]:
        """训练前能发现的问题，一次全部返回；空列表表示可以开始。"""
        ...

    def train(
        self, job: TrainJob, out: Path, on_epoch: Callable[[dict[str, Any]], None]
    ) -> TrainResult:
        """在 out 目录里训练；每一轮结束调用一次 on_epoch（一行指标）。"""
        ...


import_all("pitchside_ads.train.trainers", into=TRAINERS)  # 隔离导入：一个训练器坏了，其余照常

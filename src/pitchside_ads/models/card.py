"""模型说明 model.json（ADR 0023）。

一个模型就是一次成功的训练运行：权重留在运行目录里，和它的配置、日志、每轮指标、数据集版本待在一起，
不复制到任何地方。模型的身份就是运行的引用（例如 helmet/train/20261214-103012-a7c1），知道名字就知道去哪找。

为了让“列出所有模型”又快又不需要加载几十兆的权重，每个模型有一份小小的模型说明，只放列表和筛选时要用的信息。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pitchside_ads.common.fileio import read_json, write_json

MODEL_JSON = "model.json"


@dataclass
class ModelCard:
    """一个模型的说明。

    Attributes:
        ref: 运行引用，也就是模型的身份。
        display_name: 给人看的显示名，自动生成（数据集、架构、日期时间）。
        arch: 模型架构，例如 "yolo11n"。
        task: 任务类型，例如 "detect"。
        classes: 类别表，顺序就是类别编号。
        imgsz: 训练时的输入尺寸。
        dataset: 数据集版本，例如 "helmet@3f9a1c2b7e4d"。
        dataset_fp: 数据集指纹。
        metrics: 指标摘要（训练框架验证集上的结果，正式的评估在 D6）。
        weights: 权重：{"best": 相对运行目录的路径, "md5": 校验值}。
        aliases: 别名，例如 ["helmet-prod"]。
        mlflow_run: 对应的 MLflow 记录编号。
        created_at: 训练完成的时间。
        simulated: 工程模拟产物，不能自动作为默认模型。
        predictor: 用哪个预测器运行这个模型，由训练它的训练器声明（D6）。
        thresholds: 每个类别的推理阈值，由评估结果选出（D6）；推理从这里读，而不是写死在代码里。
        thresholds_from: 阈值来自哪一次评估。
        exports: 导出记录（D7），每项写明格式、文件（相对运行目录）、md5、参数、工具版本、运行环境、核对结果。
    """

    ref: str
    display_name: str
    arch: str
    task: str
    classes: list[str]
    imgsz: int
    dataset: str
    dataset_fp: str
    metrics: dict[str, float]
    weights: dict[str, str]
    aliases: list[str] = field(default_factory=list)
    mlflow_run: str | None = None
    created_at: str = ""
    predictor: str = ""
    thresholds: dict[str, float] = field(default_factory=dict)
    thresholds_from: str = ""
    exports: list[dict[str, Any]] = field(default_factory=list)
    simulated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """写进 model.json 的内容。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCard:
        """从 model.json 的内容创建；不认识的字段忽略（以后的阶段会往里加内容）。"""
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        # 旧版卡片没有模拟标识，按课程 demo 后端兼容。
        known.setdefault("simulated", known.get("predictor") == "demo")
        return cls(**known)


def display_name_of(dataset: str, arch: str, run_id: str) -> str:
    """自动生成的显示名：数据集-架构-日期-时分，例如 helmet-yolo11n-20261214-1030。"""
    return f"{dataset}-{arch}-{run_id[:13]}"


def write_card(run_dir: Path, card: ModelCard) -> Path:
    """把模型说明原子地写进运行目录。"""
    path = Path(run_dir) / MODEL_JSON
    write_json(path, card.to_dict())
    return path


def read_card(run_dir: Path) -> ModelCard:
    """读出运行目录里的模型说明。"""
    return ModelCard.from_dict(read_json(Path(run_dir) / MODEL_JSON))

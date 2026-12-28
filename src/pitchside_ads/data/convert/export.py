"""导出训练格式：按划分分目录写出 YOLO，并由程序生成 data.yaml（ADR 0017）。

手写 data.yaml 很容易出事：类别顺序和标签里的编号对不上，训出来的类别是反的；路径写成自己电脑上的
绝对路径，换台电脑就失效。这些信息其实都已经有了：类别顺序在数据集配置里，路径在导出时就知道，
划分在 Split 里。所以 data.yaml 由程序生成，不手改；要改就改配置，重新生成。

导出的目录结构（训练框架 Ultralytics 能直接读）：

    train/images/…  train/labels/…  val/…  test/…  data.yaml

data.yaml 里不写 path：按 Ultralytics 的规则，没有 path 时以 data.yaml 所在的目录为数据集的根目录，
整个目录搬到哪里都能用。写成 ``path: .`` 反而会被理解成“当前工作目录”。
"""

from __future__ import annotations

from pathlib import Path

from pitchside_ads.common.fileio import write_yaml
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.model import PARTS, Sample, Split

TRAIN_FORMAT = "yolo"  # 训练用的格式
DATA_YAML = "data.yaml"
HEADER = "由程序生成，请勿手改；要修改请改数据集配置后重新生成"


def export_training(
    samples: list[Sample],
    split: Split,
    out: Path,
    *,
    classes: tuple[str, ...],
    images: Path,
    task: str = "detect",
) -> list[str]:
    """按划分把样本写成 YOLO 格式，每一份一个子目录，再生成 data.yaml。

    Args:
        samples: 统一表示的样本。
        split: 划分结果，每个样本都必须有去向。
        out: 输出目录（应当是空的）。
        classes: 类别表，顺序就是类别编号。
        images: 原始图片所在的目录。

    Returns:
        写出时丢弃了哪些信息的说明（各份合并、去掉重复）。

    Raises:
        ValueError: 有样本不在划分里（程序缺陷：划分必须覆盖全部样本）。
        AnnotationError: 有目标的类别不在类别表里。
    """
    missing = [s.id for s in samples if s.id not in split.assignment]
    if missing:
        raise ValueError(f"有 {len(missing)} 个样本不在划分里，例如 {missing[0]}")
    writer = WRITERS.get(TRAIN_FORMAT)
    notes: list[str] = []
    for part in PARTS:
        members = [s for s in samples if split.assignment[s.id] == part]
        notes += writer(members, out / part, classes=classes, images=images, task=task)
        for sub in ("images", "labels"):  # 一张图都没有的份也建好目录，data.yaml 里的路径才都存在
            (out / part / sub).mkdir(parents=True, exist_ok=True)
    write_yaml(
        out / DATA_YAML,
        {**{part: f"{part}/images" for part in PARTS}, "nc": len(classes), "names": list(classes)},
        header=HEADER,
    )
    return list(dict.fromkeys(notes))

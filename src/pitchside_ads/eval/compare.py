"""只比较能比较的（ADR 0025）。

两次评估能不能比，取决于三件事是否都相同：数据集版本、被评估的那一份有哪些样本、评估参数。
它们一起算成可比较指纹，每次评估都记下。比较时只把指纹相同的评估放进同一张表。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval.service import METRICS


@dataclass(frozen=True)
class Evaluation:
    """一次完成了的评估。

    Attributes:
        ref: 评估运行的引用。
        metrics: metrics.json 的内容。
    """

    ref: str
    metrics: dict[str, Any]

    @property
    def comparable(self) -> str:
        """可比较指纹。"""
        return self.metrics["comparable"]


def list_evaluations(dataset: str | None = None) -> list[Evaluation]:
    """全部完成了的评估（有 metrics.json 的评估运行），新的在前。

    Args:
        dataset: 只看这个数据集的评估；写成“名称”或“名称@版本编号”。
    """
    found = []
    for path in runs_dir().glob(f"*/eval/*/{METRICS}"):
        metrics = read_json(path)
        if dataset and not (
            metrics["dataset"] == dataset or metrics["dataset"].startswith(f"{dataset}@")
        ):
            continue
        found.append(Evaluation("/".join(path.parent.relative_to(runs_dir()).parts), metrics))
    return sorted(found, key=lambda e: e.ref.split("/")[-1], reverse=True)


def group_by_comparable(evaluations: list[Evaluation]) -> list[list[Evaluation]]:
    """按可比较指纹分组；含有最新评估的组排在最前，组内新的在前。"""
    groups: dict[str, list[Evaluation]] = {}
    for e in evaluations:  # evaluations 已经新的在前，所以第一个出现的组就是最新的
        groups.setdefault(e.comparable, []).append(e)
    return list(groups.values())

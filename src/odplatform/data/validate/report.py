"""问题与报告（ADR 0018）。

每个问题都写清：哪个检查项、什么问题（问题代码）、多严重、在哪（样本、第几个目标）、怎么办（建议动作）。
检查项只提出建议动作，不动手修改：真正的修改由清洗按配置统一执行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SEVERITIES = ("error", "warning", "info")  # 错误、警告、提示
ACTIONS = ("drop_sample", "drop_object", "clip_box")  # 丢弃样本、丢弃目标、把框裁剪到图内
SEVERITY_TEXT = {"error": "错误", "warning": "警告", "info": "提示"}
ACTION_TEXT = {"drop_sample": "丢弃样本", "drop_object": "丢弃目标", "clip_box": "裁剪框", "": "无"}


@dataclass(frozen=True)
class Issue:
    """检查发现的一个问题。

    Attributes:
        check: 发现它的检查项，例如 "boxes"。
        code: 问题代码，例如 "out_of_bounds"；清洗按问题代码决定执行哪些建议动作。
        severity: "error"、"warning" 或 "info"。
        message: 写给人看的说明。
        sample: 样本身份；与具体样本无关时为空。
        target: 第几个目标（从 0 起）；与目标无关时为 None。
        action: 建议动作，ACTIONS 之一；没有建议时为空。

    Raises:
        ValueError: 严重程度或建议动作不在规定的范围内（检查项的缺陷）。
    """

    check: str
    code: str
    severity: str
    message: str
    sample: str = ""
    target: int | None = None
    action: str = ""

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"严重程度“{self.severity}”不在 {SEVERITIES} 之内")
        if self.action and self.action not in ACTIONS:
            raise ValueError(f"建议动作“{self.action}”不在 {ACTIONS} 之内")

    def to_dict(self) -> dict[str, Any]:
        """写进报告的形式。"""
        return {k: v for k, v in self.__dict__.items() if v not in ("", None)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Issue:
        """从报告里的一项创建。"""
        return cls(**data)


@dataclass
class Report:
    """一次质检的报告。

    Attributes:
        snapshot: 被检查的快照的指纹：报告对应的就是那一刻的数据。
        issues: 发现的问题。
        skipped: 停用的检查项 → 停用原因。
        failed: 自身出错的检查项 → 出错说明（其余检查不受影响）。
        stopped: 没有执行重检查时的原因；执行了时为空。
    """

    snapshot: str
    issues: list[Issue] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    stopped: str = ""

    def count(self, severity: str) -> int:
        """某个严重程度的问题有几个。"""
        return sum(i.severity == severity for i in self.issues)

    def errors(self) -> list[Issue]:
        """全部错误级别的问题。"""
        return [i for i in self.issues if i.severity == "error"]

    def merge(self, other: Report) -> Report:
        """把另一份报告（比如后置质检的）合并进来，返回合并后的新报告。快照取 other 的。"""
        return Report(
            other.snapshot,
            [*self.issues, *other.issues],
            {**self.skipped, **other.skipped},
            {**self.failed, **other.failed},
            self.stopped or other.stopped,
        )

    def summary(self) -> str:
        """一句话的统计，例如“共 2 个错误、1 个警告、0 个提示；跳过 1 项；出错 1 项”。"""
        text = f"共 {self.count('error')} 个错误、{self.count('warning')} 个警告、{self.count('info')} 个提示"
        if self.skipped:
            text += f"；跳过 {len(self.skipped)} 项"
        if self.failed:
            text += f"；出错 {len(self.failed)} 项"
        return text

    def to_dict(self) -> dict[str, Any]:
        """写成 report.json 的内容。"""
        return {
            "snapshot": self.snapshot,
            "summary": {s: self.count(s) for s in SEVERITIES},
            "issues": [i.to_dict() for i in self.issues],
            "skipped": self.skipped,
            "failed": self.failed,
            "stopped": self.stopped,
        }

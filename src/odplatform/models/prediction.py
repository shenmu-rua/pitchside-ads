"""统一的预测结果（ADR 0026）：不管用哪个框架、哪种后端，预测器都交出同一种格式。

评估（D6）和推理（D8）都只认这种格式，不认识任何框架的输出对象。框是绝对像素坐标，左上角 (x1, y1)、
右下角 (x2, y2)，和数据模块的统一表示一样保留到 0.01 像素；类别用名字，不用编号：编号只在某个框架内部有意义。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Detection:
    """一个预测框。

    Attributes:
        cls: 类别名，例如 "helmet"。
        score: 置信度，0～1。
        x1, y1, x2, y2: 框的左上角和右下角，绝对像素。

    Raises:
        ValueError: 置信度不在 0～1 之间，或者右下角在左上角的左边、上边（预测器的缺陷）。
    """

    cls: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            object.__setattr__(self, name, round(float(getattr(self, name)), 2))
        object.__setattr__(self, "score", round(float(self.score), 6))
        if not 0 <= self.score <= 1:
            raise ValueError(f"置信度应在 0～1 之间，实际是 {self.score}")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"框的右下角在左上角之前：{self.box}")

    @property
    def box(self) -> tuple[float, float, float, float]:
        """(x1, y1, x2, y2)。"""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> float:
        """框的面积（像素²）。"""
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def to_dict(self) -> dict[str, Any]:
        """写进 predictions.jsonl 的形式。"""
        return {"cls": self.cls, "score": self.score, "box": list(self.box)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Detection:
        """从 to_dict 的结果创建。"""
        return cls(data["cls"], data["score"], *data["box"])

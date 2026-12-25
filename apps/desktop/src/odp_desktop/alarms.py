"""告警（FR-D8）：告警类别连续出现 N 帧就告警；冷却时间内不重复告警。

这是不依赖 Qt 的纯逻辑，单独测试。“连续”按收到的帧算：实时模式丢掉的帧不算中断。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from odplatform.models.prediction import Detection


@dataclass(frozen=True)
class AlarmEvent:
    """一次告警：第几帧、几个人、什么时候。"""

    index: int
    count: int
    at: float  # time.time()，用来显示时间


class AlarmTracker:
    """跟踪告警类别的连续出现。

    Args:
        alert_class: 告警类别，例如 head（未戴安全帽）。
        frames: 连续出现几帧才告警。
        cooldown_s: 告警之后多少秒内不再告警。
        clock: 计时用的时钟（测试里换成假的）。
    """

    def __init__(
        self,
        alert_class: str,
        frames: int = 3,
        cooldown_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.alert_class, self.frames, self.cooldown_s, self.clock = (
            alert_class,
            max(1, frames),
            cooldown_s,
            clock,
        )
        self.streak = 0
        self.count = 0
        self._last: float | None = None

    @property
    def active(self) -> bool:
        """现在是不是处在告警状态（连续出现已经达到 N 帧）：界面据此显示红框和横幅。"""
        return self.streak >= self.frames

    def update(self, index: int, detections: Sequence[Detection]) -> AlarmEvent | None:
        """收到一帧的检测结果；该告警时返回一次告警，否则返回 None。"""
        self.count = sum(d.cls == self.alert_class for d in detections)
        self.streak = self.streak + 1 if self.count else 0
        if not self.active:
            return None
        now = self.clock()
        if self._last is not None and now - self._last < self.cooldown_s:
            return None
        self._last = now
        return AlarmEvent(index, self.count, time.time())

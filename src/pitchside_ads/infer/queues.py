"""有上限的队列（ADR 0030）：流水线各阶段之间用它连接。

队列必须有上限。没有上限而后面的阶段比前面慢，帧就会在队列里越积越多：内存不断上涨，延迟越来越大，
你看到的画面是十秒前的。有上限的队列会形成“反压”：后面慢了，前面要么等，要么丢。等还是丢，取决于场景：

- 实时（realtime，摄像头）：满了就丢掉最旧的一帧，保证看到的永远是最新的画面；
- 离线（offline，处理一段录像）：满了就等，一帧都不能丢。

另外两件事：结束时放一个结束标记 END 沿着队列传下去，每个阶段收到它就把它传给下一个、然后退出；
所有的等待都带超时，并且看一眼“停止”信号，某个阶段出错时其余阶段不会永远等下去。
"""

from __future__ import annotations

import queue
import threading
from typing import Any

END = object()  # 结束标记：上游没有更多的东西了
WAIT_S = 0.05  # 每次最多等多久，再看一眼停止信号


# 不叫 …Error：它不是错误，是整条流水线要停下
class Stopped(Exception):
    """停止信号已经发出：别再等了。"""


class StageQueue:
    """有上限的队列。

    Args:
        maxsize: 最多放几个。
        realtime: True 时满了丢最旧的；False 时满了就等。
        stop: 整条流水线共用的停止信号。

    Attributes:
        dropped: 丢掉了几个（只在实时模式下会丢）。
        peak: 队列里最多的时候有几个。
    """

    def __init__(self, maxsize: int, *, realtime: bool, stop: threading.Event) -> None:
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self.realtime, self.stop = realtime, stop
        self.dropped = self.peak = 0

    def put(self, item: Any) -> None:
        """放进一个。离线模式满了就等；实时模式满了丢最旧的一个（结束标记不会被丢）。

        Raises:
            Stopped: 等待期间停止信号发出了。
        """
        while True:
            if self.stop.is_set():
                raise Stopped
            try:
                if self.realtime:
                    self._queue.put_nowait(item)
                else:
                    self._queue.put(item, timeout=WAIT_S)
                break
            except queue.Full:
                if self.realtime and not self._drop_oldest():
                    self.dropped += 1  # 队列里只剩结束标记：后面已经没人要新的东西了，丢掉新来的
                    return
        self.peak = max(self.peak, self._queue.qsize())

    def get(self) -> Any:
        """取出一个；空的就等。

        Raises:
            Stopped: 等待期间停止信号发出了。
        """
        while True:
            if self.stop.is_set():
                raise Stopped
            try:
                return self._queue.get(timeout=WAIT_S)
            except queue.Empty:
                continue

    def close(self) -> None:
        """放进结束标记。"""
        self.put(END)

    def _drop_oldest(self) -> bool:
        """丢掉最旧的一个，腾出位置；最旧的是结束标记时不丢，返回 False。"""
        try:
            oldest = self._queue.get_nowait()
        except queue.Empty:
            return True
        if oldest is END:  # 结束标记不能丢：放回去（它本来就是最后一个）
            self._queue.put_nowait(oldest)
            return False
        self.dropped += 1
        return True

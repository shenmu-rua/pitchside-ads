"""有上限的队列：实时满了丢最旧的；离线满了就等；停止信号让等待的一方立刻退出；结束标记不会被丢。"""

import threading
import time

import pytest

from pitchside_ads.infer.queues import END, StageQueue, Stopped


def test_realtime_drops_the_oldest():
    """实时：容量 2，放进 5 个，留下最新的 2 个，丢了 3 个；队列从没超过上限。"""
    q = StageQueue(2, realtime=True, stop=threading.Event())
    for i in range(5):
        q.put(i)
    assert (q.get(), q.get(), q.dropped, q.peak) == (3, 4, 3, 2)


def test_realtime_never_drops_the_end_marker():
    """实时模式也不会丢结束标记，否则下游永远等不到结束；结束之后再来的直接丢掉。"""
    q = StageQueue(1, realtime=True, stop=threading.Event())
    q.close()
    q.put("late")
    assert q.get() is END and q.dropped == 1


def test_offline_waits_and_drops_nothing():
    """离线：容量 1，满了就等，等消费者取走再放；一个都不丢。"""
    q = StageQueue(1, realtime=False, stop=threading.Event())
    got = []

    def consume():
        for _ in range(3):
            time.sleep(0.02)
            got.append(q.get())

    worker = threading.Thread(target=consume)
    worker.start()
    for i in range(3):
        q.put(i)
    worker.join(timeout=2)
    assert got == [0, 1, 2] and q.dropped == 0


def test_stop_releases_a_waiting_put():
    """下游出错、停止信号发出：正在等着放进去的一方立刻退出，而不是永远等下去。"""
    stop = threading.Event()
    q = StageQueue(1, realtime=False, stop=stop)
    q.put("first")
    threading.Timer(0.1, stop.set).start()
    started = time.perf_counter()
    with pytest.raises(Stopped):
        q.put("second")
    assert time.perf_counter() - started < 1

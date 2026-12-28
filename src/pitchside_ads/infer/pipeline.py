"""多线程流水线（ADR 0030）。

串行循环里，同一时刻只有一个阶段在干活：取帧时模型闲着，推理时网络在等着。像工厂的流水线一样，
把取帧、推理、绘制、输出拆成四个阶段，每个阶段一个线程，阶段之间用有上限的队列连接：取帧线程在读第 3 帧时，
推理线程在算第 2 帧，绘制线程在画第 1 帧，大家同时干活。

    吞吐量由最慢的那一段决定：每秒帧数 = 1 / max(各段耗时)；但每一帧仍要依次经过所有阶段，单帧延迟没有变短。

Python 有全局解释器锁，多线程有用吗？有用：图像解码、模型推理、图像缩放大多在 C/C++ 代码里执行，执行期间会释放这把锁。

三个细节：
- 结束：取帧线程读完了，放一个结束标记沿着队列传下去，每个线程依次退出；
- 出错：任何一个线程出错，记下是哪个阶段、什么错误，所有阶段立刻退出，再把错误报告出来；
- 叫停：先让取帧停下，已经取到的帧处理完、写出去；做得太慢时不再等，所有阶段立刻退出；
- 计时：D0 的计时工具通过上下文变量找到“当前运行”，新线程默认看不到它，所以每个线程都在主线程上下文的副本里运行。
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.perf import timer
from pitchside_ads.common.run import Run
from pitchside_ads.infer.frames import STOP_SIGNAL
from pitchside_ads.infer.output import StopRequested
from pitchside_ads.infer.queues import END, StageQueue, Stopped
from pitchside_ads.infer.service import InferPlan, open_outputs, predict_frame, render_frame

logger = logging.getLogger(__name__)
DRAIN_S = 0.6  # 叫停之后，已经取到的帧最多再处理多久
STOP_GRACE_S = 1.0  # 叫停之后最多再等多久（D9 桌面端 FR-D6：1 秒内停下）


class PipelineError(PitchsideError):
    """流水线的某个阶段出错了。"""


def run_pipeline(
    plan: InferPlan, *, run: Run, stop: threading.Event | None = None
) -> dict[str, Any]:
    """用多线程流水线推理。

    Args:
        plan: 准备好的推理。
        run: 这次运行。
        stop: 外部的停止信号（D9）：界面上点“停止”时设置它，不再取新的帧，已经取到的处理完就停，
            结果里 stopped 为 True。不传时流水线自己建一个。

    Returns:
        {"frames", "seconds", "fps", "stopped", "dropped"（实时模式下丢掉的帧数）, "peak"（各队列最多时有几帧）}

    Raises:
        PipelineError: 某个阶段出错（说明是哪个阶段）。
        KeyboardInterrupt: 按了 Ctrl+C：先让各个线程停下，再往外抛。
    """
    spec = plan.config.pipeline
    realtime = spec.mode == "realtime"
    stop = stop if stop is not None else threading.Event()
    abort = threading.Event()  # 所有阶段立刻退出：出错了，或者叫停之后迟迟做不完
    frames_q, detected_q, rendered_q = (
        StageQueue(spec.queue_size, realtime=realtime, stop=abort) for _ in range(3)
    )
    outputs = open_outputs(plan, run.dir)
    state: dict[str, Any] = {"frames": 0, "errors": []}

    def quit_now() -> None:
        stop.set()  # 帧源可能正在等待重连，它看的是这个信号
        abort.set()

    def capture() -> None:
        frames = plan.frames()
        try:
            while not stop.is_set():
                with timer("取帧"):
                    frame = next(frames, None)
                if frame is None:
                    break
                frames_q.put(frame)
        finally:
            close = getattr(frames, "close", None)
            if close is not None:
                close()  # 让帧源的 finally 立刻执行：释放摄像头、关掉网络流
        frames_q.close()

    def predict() -> None:
        while (frame := frames_q.get()) is not END:
            with timer("推理"):
                detections = predict_frame(plan, frame)
            detected_q.put((frame, detections))
        detected_q.close()

    def render() -> None:
        while (item := detected_q.get()) is not END:
            frame, detections = item
            with timer("绘制"):
                rendered = render_frame(plan, frame, detections)
            rendered_q.put((frame, detections, rendered))
        rendered_q.close()

    def output() -> None:
        while (item := rendered_q.get()) is not END:
            with timer("输出"):
                try:
                    for out in outputs:
                        out.write(*item)
                except StopRequested as exc:
                    logger.info("推理被叫停：%s", exc)
                    quit_now()  # 使用者关掉了窗口：后面的帧没有地方可去
                    return
            state["frames"] += 1

    def guarded(name: str, fn: Callable[[], None]) -> Callable[[], None]:
        def body() -> None:
            try:
                fn()
            except Stopped:
                pass  # 别的阶段出错或者被叫停了：安静地退出
            except BaseException as exc:  # 线程里的任何错误都要传出来，否则其余线程会永远等下去
                state["errors"].append((name, exc))
                logger.debug("流水线的“%s”阶段出错", name, exc_info=True)
                quit_now()

        return body

    stages = (("取帧", capture), ("推理", predict), ("绘制", render), ("输出", output))
    token = STOP_SIGNAL.set(stop)  # 线程复制的是此刻的上下文：帧源里拿到的就是这个停止信号
    threads = [
        threading.Thread(
            target=contextvars.copy_context().run,
            args=(guarded(name, fn),),
            name=f"pitchside-{name}",
            daemon=True,
        )
        for name, fn in stages
    ]
    STOP_SIGNAL.reset(token)
    start = time.perf_counter()
    for t in threads:
        t.start()
    try:
        _wait(threads, stop, abort)
    except KeyboardInterrupt:
        quit_now()
        for t in threads:
            t.join(timeout=2)
        raise
    finally:
        for out in outputs:
            out.close()
    if state["errors"]:
        name, exc = state["errors"][0]
        raise PipelineError(
            f"流水线的“{name}”阶段出错：{type(exc).__name__}: {exc}",
            hint="完整的堆栈在这次运行的 run.log 里",
        ) from exc
    seconds = time.perf_counter() - start
    queues = (frames_q, detected_q, rendered_q)
    return {
        "frames": state["frames"],
        "seconds": round(seconds, 3),
        "fps": round(state["frames"] / seconds, 2) if seconds else 0.0,
        "stopped": stop.is_set(),
        "dropped": sum(q.dropped for q in queues),
        "peak": [q.peak for q in queues],
    }


def _wait(threads: list[threading.Thread], stop: threading.Event, abort: threading.Event) -> None:
    """等各个线程结束。叫停之后，已经取到的帧最多再处理 DRAIN_S 秒，做不完就让所有阶段立刻退出。

    最多再等 STOP_GRACE_S 秒：其余阶段都已退出、只剩取帧线程还卡在读设备上时，不再等它
    （它是守护线程，读操作超时返回后自己退出并释放设备），整条流水线按时停下。
    """
    asked: float | None = None  # 什么时候叫停的
    capture, *others = threads
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=0.02)
        if not stop.is_set():
            continue
        now = time.monotonic()
        asked = asked or now
        if now - asked > DRAIN_S:
            abort.set()
        if (
            now - asked > STOP_GRACE_S
            and capture.is_alive()
            and not any(t.is_alive() for t in others)
        ):
            logger.warning("取帧还卡在读设备上，不再等它：设备会在这次读取超时后释放")
            return

"""一次检测（FR-D6、D7、D11、D13）：把界面上的选择交给核心库，把核心库画好的帧交回界面。

    界面线程                       后台线程（InferenceWorker）           核心库的流水线线程
    点“开始” ──► 拼推理配置 ──► plan_inference（加载模型、预热）
                                   start_run（一次推理运行）
                                   run_pipeline ─────────────────► 取帧 → 推理 → 绘制 → 输出
    显示画面 ◄── Qt 信号（排队）◄────────────────────────────── DesktopOutput.write
    点“停止” ──► stop 事件 ─────────────────────────────────────► 各阶段很快退出

桌面端在核心库的输出表里登记一个输出 desktop：流水线把画好的帧交给它，它再通过 Qt 信号交给界面线程。
它在流水线的线程里运行，所以绝不碰任何控件。推理配置只能写可以存成 YAML 的东西，所以配置里写的是接收者的编号，
真正的接收者放在 SINKS 里按编号查找。
"""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from odp_desktop.alarms import AlarmTracker
from odp_desktop.settings import DesktopSettings
from odp_desktop.sources import source_part
from odplatform.common.errors import OdpError
from odplatform.common.run import start_run
from odplatform.infer.config import parse_infer_config
from odplatform.infer.frames import Frame
from odplatform.infer.output import OUTPUTS
from odplatform.infer.pipeline import run_pipeline
from odplatform.infer.service import plan_inference

logger = logging.getLogger(__name__)
SINKS: dict[str, FrameSink] = {}
LIVE_SOURCES = ("camera", "rtsp")  # 实时来源：处理不过来时丢旧帧
ALARMS_DIR = "alarms"
RECONNECT_LOGGER = "odplatform.infer.sources.live"  # 网络流断线重连时，核心库在这里写警告


def to_qimage(image: Image.Image) -> QImage:
    """Pillow 的 RGB 图像 → QImage。最后的 copy() 不能省：否则 QImage 指向的内存随 Pillow 的图像一起被回收。"""
    rgb = image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    return QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()


class FrameSink(QObject):
    """界面这一侧的接收者：在流水线的线程里被调用，只发信号。

    Args:
        tracker: 告警跟踪；None 表示不告警。
        save_shots: 告警时把那一帧画好的图存进本次运行目录的 alarms/。
    """

    frame_ready = Signal(
        QImage, dict
    )  # 画好的帧；{index, timestamp, counts, alarm_active, alarm_count}
    alarm = Signal(dict)  # {index, count, at, shot}

    def __init__(self, tracker: AlarmTracker | None = None, save_shots: bool = False) -> None:
        super().__init__()
        self.tracker, self.save_shots = tracker, save_shots

    def receive(
        self, frame: Frame, detections: list, rendered: Image.Image | None, folder: Path
    ) -> None:
        counts: dict[str, int] = {}
        for d in detections:
            counts[d.cls] = counts.get(d.cls, 0) + 1
        event = self.tracker.update(frame.index, detections) if self.tracker else None
        info = {
            "index": frame.index,
            "timestamp": frame.timestamp,
            "counts": counts,
            "alarm_active": bool(self.tracker and self.tracker.active),
            "alarm_count": self.tracker.count if self.tracker else 0,
        }
        shown = rendered if rendered is not None else frame.image
        self.frame_ready.emit(to_qimage(shown), info)
        if event is not None:
            shot = ""
            if self.save_shots:  # 存截图在流水线的线程里做：不占界面线程
                path = folder / ALARMS_DIR / f"{event.index:06d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                shown.save(path, quality=90)
                shot = str(path)
            self.alarm.emit(
                {"index": event.index, "count": event.count, "at": event.at, "shot": shot}
            )


@OUTPUTS.register("desktop", description="把画好的帧交给桌面端的界面（桌面端登记）", rendered=True)
class DesktopOutput:
    """核心库输出表里的一项：把帧交给编号为 sink 的接收者。"""

    def __init__(self, folder: Path, *, sink: str) -> None:
        self.folder, self.sink = folder, SINKS[sink]

    def write(self, frame: Frame, detections: list, rendered: Image.Image | None) -> None:
        self.sink.receive(frame, detections, rendered, self.folder)

    def close(self) -> None:
        """没有要收尾的：文件类的输出由核心库自己关。"""


def build_config(settings: DesktopSettings, sink: str) -> dict[str, Any]:
    """界面上的选择 → 推理配置（和命令行的 configs/infer/*.yaml 是同一种东西）。"""
    live = settings.source in LIVE_SOURCES or (settings.source == "video" and settings.pace)
    outputs: list[dict[str, Any]] = [{"type": "desktop", "params": {"sink": sink}}]
    if settings.save_results:
        outputs.append({"type": "json"})
        if OUTPUTS.missing("video"):  # 没装 OpenCV：照样保存 JSON，视频只能不存了
            logger.warning(
                "没有安装 OpenCV，只保存检测结果（JSON），不保存视频：uv sync --all-packages --extra infer"
            )
        else:
            outputs.append({"type": "video", "params": {"fps": settings.fps or 25.0}})
    return {
        "source": source_part(settings),
        "model": settings.model,
        "backend": settings.backend,
        "outputs": outputs,
        "pipeline": {
            "threads": True,
            "mode": "realtime" if live else "offline",
            "queue_size": 2 if live else 4,
        },
    }


class InferenceWorker(QThread):
    """一次检测的后台线程：准备推理（加载模型）、开一次推理运行、跑流水线。"""

    started_run = Signal(str, dict)  # 运行引用；{model, backend, thresholds, dir}
    finished_run = Signal(dict)  # 流水线的结果，另加 run、dir
    failed = Signal(str, str)  # 说明、提示

    def __init__(
        self, settings: DesktopSettings, sink: FrameSink, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.sink_id = uuid.uuid4().hex[:8]
        SINKS[self.sink_id] = sink
        self.stop_event = threading.Event()
        self.watcher = ReconnectWatcher()

    def request_stop(self) -> None:
        """要求停下：流水线 1 秒内退出，包括网络流正在等待重连的时候。"""
        self.stop_event.set()

    def run(self) -> None:
        try:
            self._run()
        except OdpError as exc:
            self.failed.emit(exc.message, exc.hint)
        except Exception as exc:  # 意外的错误：完整堆栈写进日志，界面上只给一句话
            logger.exception("检测出错")
            self.failed.emit(f"{type(exc).__name__}: {exc}", "完整的出错信息在日志里")
        finally:
            SINKS.pop(self.sink_id, None)

    def _run(self) -> None:
        data = build_config(self.settings, self.sink_id)
        config = parse_infer_config(data, name="desktop", where="桌面端")
        logger.info("正在加载模型 %s", self.settings.model)
        plan = plan_inference(config)
        card = plan.model.card
        recorded = {
            **config.to_dict(),
            "backend": config.backend or card.predictor,
            "thresholds": plan.thresholds,
        }
        with start_run(
            "infer", dataset=card.dataset.partition("@")[0], config=recorded, command="odp-desktop"
        ) as run:
            run.add_input("model", card.ref)
            info = {
                "model": card.display_name,
                "backend": recorded["backend"],
                "thresholds": plan.thresholds,
                "dir": str(run.dir),
                "names": dict(plan.renderer.names),  # 类别的显示名，横幅里用
            }
            self.started_run.emit(run.ref, info)
            with self.watcher:
                result = run_pipeline(plan, run=run, stop=self.stop_event)
            run.summary.update(result)
        self.finished_run.emit({**result, "run": run.ref, "dir": str(run.dir)})


class ReconnectWatcher(QObject):
    """把核心库“网络流断开了、几秒后重连”的警告变成界面上的状态（FR-D10）。

    给核心库的日志记录器挂一个处理器，不用改核心库的代码；处理器在流水线的线程里被调用，只发信号。
    """

    reconnecting = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.handler = _SignalHandler(self.reconnecting)

    def __enter__(self) -> ReconnectWatcher:
        logging.getLogger(RECONNECT_LOGGER).addHandler(self.handler)
        return self

    def __exit__(self, *exc: object) -> None:
        logging.getLogger(RECONNECT_LOGGER).removeHandler(self.handler)


class _SignalHandler(logging.Handler):
    """日志记录 → Qt 信号。"""

    def __init__(self, signal) -> None:
        super().__init__(logging.WARNING)
        self.signal = signal

    def emit(self, record: logging.LogRecord) -> None:
        self.signal.emit(record.getMessage())

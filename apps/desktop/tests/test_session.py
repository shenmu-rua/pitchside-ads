"""一次检测：界面的选择交给核心库，画好的帧交回界面；停止很快生效；出错时对话框说清楚，不出现堆栈。"""

import logging
import time
from pathlib import Path

from odp_desktop.main_window import MainWindow
from odp_desktop.session import RECONNECT_LOGGER, ReconnectWatcher
from odp_desktop.settings import DesktopSettings, save_settings
from odplatform.common.fileio import read_json, read_yaml
from odplatform.common.runs import list_runs
from odplatform.infer.draw import Renderer
from odplatform.models.predictors.demo import DemoPredictor


def wait_until(qapp, predicate, timeout=10.0):
    """处理界面事件，直到 predicate() 为真；超时返回 False。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def window_for(qapp, **changes):
    """按给定的设置打开主窗口：默认用图片文件夹 pics/images 和 helmet-prod。"""
    settings = DesktopSettings(
        model="helmet/train/20261214-100000-aaaa",
        backend="demo",
        source="folder",
        folder="pics/images",
    )
    for key, value in changes.items():
        setattr(settings, key, value)
    save_settings(settings)
    window = MainWindow()
    window.show()
    return window


def test_a_folder_is_detected_and_recorded_as_a_run(qapp, make_model, labeled_images):
    """6 张图：界面显示了 6 帧；这是一次推理运行，配置里有桌面端的输出，状态是成功。"""
    make_model()
    window = window_for(qapp)
    window.start()
    assert window.is_running() and not window.btn_start.isEnabled()
    assert wait_until(qapp, lambda: not window.is_running())
    assert window.frames_shown == 6 and window.view.image() is not None
    [record] = list_runs(stage="infer")
    assert (
        record["status"] == "succeeded"
        and record["inputs"]["model"] == "helmet/train/20261214-100000-aaaa"
    )
    config = read_yaml(Path(window.run_dir) / "config.yaml")
    assert config["outputs"][0]["type"] == "desktop" and config["thresholds"] == {
        "helmet": 0.5,
        "head": 0.5,
    }
    assert "已完成：共 6 帧" in window.st_msg.text()
    window.close()


def test_stop_takes_effect_quickly(qapp, make_model, labeled_images, monkeypatch):
    """60 张图、每张推理 50 毫秒：看到第一帧后点停止，1 秒内停下，结果标明已停止。"""
    real = DemoPredictor.predict

    def slow(self, images):
        time.sleep(0.05)
        return real(self, images)

    monkeypatch.setattr(DemoPredictor, "predict", slow)
    for i in range(6, 60):
        (labeled_images / f"cam_{i}.jpg").write_bytes((labeled_images / "cam_0.jpg").read_bytes())
    make_model()
    window = window_for(qapp)
    window.start()
    assert wait_until(qapp, lambda: window.frames_shown > 0)
    started = time.monotonic()
    window.stop()
    assert wait_until(qapp, lambda: not window.is_running(), timeout=5)
    assert time.monotonic() - started < 1.0
    assert "已停止" in window.st_msg.text() and window.frames_shown < 60
    window.close()


def test_pipeline_error_is_shown_without_a_stack_trace(
    qapp, make_model, labeled_images, monkeypatch
):
    """绘制出错：对话框说明是哪个阶段、什么错误；没有堆栈；界面回到可以再开始的状态。"""

    def broken(self, image, detections):
        raise ValueError("字体文件坏了")

    monkeypatch.setattr(Renderer, "draw", broken)
    make_model()
    window = window_for(qapp)
    window.start()
    assert wait_until(qapp, lambda: not window.is_running())
    box = window.error_box
    assert (
        box is not None
        and "“绘制”阶段出错" in box.text()
        and "Traceback" not in box.text() + box.informativeText()
    )
    assert window.btn_start.isEnabled() and window.st_state.property("state") == "error"
    window.close()


def test_missing_choice_is_explained_before_starting(qapp, make_model, workspace):
    """没填图片文件夹：开始之前就提示，不开运行。"""
    make_model()
    window = window_for(qapp, folder="")
    window.start()
    assert not window.is_running() and "请先填写图片文件夹" in window.error_box.text()
    assert list_runs(stage="infer") == []
    window.close()


def test_run_json_records_the_session(qapp, make_model, labeled_images):
    """运行记录里有流水线的结果（帧数、帧率）。"""
    make_model()
    window = window_for(qapp)
    window.start()
    assert wait_until(qapp, lambda: not window.is_running())
    summary = read_json(Path(window.run_dir) / "run.json")["summary"]
    assert summary["frames"] == 6 and summary["stopped"] is False
    window.close()


def test_alarm_shows_banner_and_saves_a_shot(qapp, make_model, labeled_images):
    """每张图都有一个 head：第 3 帧告警；冷却时间内只记一条；红框和横幅显示；截图存进运行目录的 alarms/。"""
    make_model()
    window = window_for(
        qapp, alert_class="head", alert_frames=3, cooldown_s=60.0, save_alarm_shots=True
    )
    window.start()
    assert wait_until(qapp, lambda: not window.is_running())
    assert window.alarm_list.count() == 1 and "第 2 帧" in window.alarm_list.item(0).text()
    assert (Path(window.run_dir) / "alarms" / "000002.jpg").is_file()
    assert window.metrics["已显示"].text() == "6 帧" and window.metrics["丢帧"].text() == "0 帧"
    window.close()


def test_banner_while_running(qapp, make_model, labeled_images, monkeypatch):
    """运行中处在告警状态：画面有红框，横幅写明显示名和人数。"""
    real = DemoPredictor.predict

    def slow(self, images):
        time.sleep(0.05)
        return real(self, images)

    monkeypatch.setattr(DemoPredictor, "predict", slow)
    for i in range(6, 30):
        (labeled_images / f"cam_{i}.jpg").write_bytes((labeled_images / "cam_0.jpg").read_bytes())
    for i in range(6, 30):
        (labeled_images.parent / "labels" / f"cam_{i}.txt").write_text(
            "1 0.75 0.5 0.25 0.5\n", encoding="utf-8"
        )
    make_model()
    window = window_for(qapp, alert_frames=2)
    window.start()
    assert wait_until(qapp, lambda: window.view.alarm())
    assert window.banner.isVisible() and window.banner.text().startswith("发现head（")
    window.stop()
    assert wait_until(qapp, lambda: not window.is_running())
    assert not window.banner.isVisible() and not window.view.alarm()
    window.close()


def test_reconnect_warning_becomes_a_status(qapp, make_model, workspace):
    """核心库报告网络流断开、正在重连：状态栏显示“正在重连”和原因。"""
    make_model()
    window = window_for(qapp)
    watcher = ReconnectWatcher()
    watcher.reconnecting.connect(window.on_reconnecting)
    with watcher:
        logging.getLogger(RECONNECT_LOGGER).warning("rtsp://x 断开了，3 秒后重连（第 1 次）")
    qapp.processEvents()
    assert window.st_state.text() == "● 正在重连" and "第 1 次" in window.st_msg.text()
    window.close()

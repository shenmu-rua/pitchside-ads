"""一致性（FR-D14）：同样的图片、模型、后端和阈值，桌面端与 odp infer run 的检测结果完全一致。

桌面端不写检测逻辑，两边走的是同一个核心库：这条测试守住这一点。
"""

import time
from pathlib import Path

from click.testing import CliRunner

from odp_desktop.main_window import MainWindow
from odp_desktop.settings import DesktopSettings, save_settings
from odplatform.cli import cli
from odplatform.common.fileio import read_jsonl
from odplatform.common.runs import list_runs


def test_desktop_and_command_line_agree(qapp, make_model, labeled_images, workspace):
    """同一个图片文件夹：桌面端保存的 detections.jsonl 与命令行的逐帧相同。"""
    make_model()
    settings = DesktopSettings(model="helmet/train/20261214-100000-aaaa", backend="demo", source="folder",
                               folder="pics/images", save_results=True)  # fmt: skip
    save_settings(settings)
    window = MainWindow()
    window.start()
    deadline = time.monotonic() + 10
    while window.is_running() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    desktop = read_jsonl(Path(window.run_dir) / "detections.jsonl")
    window.close()

    config = workspace / "configs" / "infer" / "same.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "source: {type: folder, params: {path: pics/images}}\nmodel: helmet-prod\nbackend: demo\noutputs: [json]\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["infer", "run", "same"])
    assert result.exit_code == 0, result.output
    cli_run = next(
        r
        for r in list_runs(stage="infer")
        if r["dir"] != Path(window.run_dir).relative_to(workspace).as_posix()
    )
    command_line = read_jsonl(workspace / cli_run["dir"] / "detections.jsonl")
    assert len(desktop) == len(command_line) == 6
    assert [r["detections"] for r in desktop] == [r["detections"] for r in command_line]

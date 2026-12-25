"""找工作区（FR-D2）：和命令行同样的规则；找不到时让使用者选，并记住。

规则在核心库里：环境变量 ODP_HOME，或者从当前目录向上找标记文件。桌面端多半是双击启动的，
当前目录不在工作区里，所以找不到时弹出对话框让使用者选一次，记在系统的 QSettings 里，下次直接用。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from odplatform.common.errors import WorkspaceError
from odplatform.common.paths import ENV_HOME, MARKER, clear_cache, get_workspace

logger = logging.getLogger(__name__)


def _qsettings() -> QSettings:
    return QSettings("ODPlatform", "odp-desktop")


def use_workspace(folder: Path) -> None:
    """改用这个工作区：设置环境变量 ODP_HOME，清掉核心库缓存的工作区，并记住它。"""
    os.environ[ENV_HOME] = str(folder)
    clear_cache()
    _qsettings().setValue("workspace", str(folder))


def is_workspace(folder: str | Path | None) -> bool:
    """这个目录是不是工作区（有标记文件）。"""
    return bool(folder) and (Path(folder) / MARKER).is_file()


def ensure_workspace(parent: QWidget | None = None, *, ask: bool = True) -> Path | None:
    """找到工作区：先按核心库的规则，再用上次记住的，最后让使用者选。都没有时返回 None。"""
    try:
        return get_workspace()
    except WorkspaceError:
        pass
    last = _qsettings().value("workspace", "")
    if is_workspace(last):
        use_workspace(Path(last))
        return get_workspace()
    while ask:
        folder = QFileDialog.getExistingDirectory(
            parent, f"选择 ODPlatform 工作区（含有 {MARKER} 的目录）"
        )
        if not folder:
            return None
        if is_workspace(folder):
            use_workspace(Path(folder))
            logger.info("使用工作区 %s", folder)
            return get_workspace()
        QMessageBox.warning(
            parent, "不是工作区", f"{folder} 里没有 {MARKER}。\n请选择用 odp init 初始化过的目录。"
        )
    return None

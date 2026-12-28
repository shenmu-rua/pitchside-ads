"""维护操作互斥。锁由系统持有，进程退出后可直接恢复。"""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from pathlib import Path

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.paths import (
    ENV_HOME,
    MARKER,
    area_dir,
    get_workspace,
    history_file,
    trash_dir,
)


class MaintenanceError(PitchsideError):
    """工作区正在维护、材料不一致，或不满足安全操作条件。"""


def require(ok, message):
    if not ok:
        raise MaintenanceError(message)


def _ordinary(path: Path, info):
    require(
        not stat.S_ISLNK(info.st_mode)
        and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
        f"拒绝链接或重解析点 {path.name}",
    )


def workspace() -> Path:
    raw = os.environ.get(ENV_HOME)
    if raw:
        specified = Path(raw).expanduser().absolute()
        require(
            ".." not in specified.parts and not str(specified).startswith(("//", "\\\\")),
            "只允许本地工作区",
        )
        for part in (*reversed(specified.parents), specified):
            _ordinary(part, part.lstat())
    root = get_workspace()
    require(not str(root).startswith(("//", "\\\\")), "只允许本地工作区")
    checked(root / MARKER)
    for path in (area_dir(".pitchside"), trash_dir(), history_file()):
        checked(path, missing=True)
    return root


def checked(path: Path, *, missing=False, shared=False):
    """逐层 lstat，缺失和断掉的链接区分处理。共享只对发布版只读输入启用。"""
    root = get_workspace()
    require(path.is_relative_to(root) and ".." not in path.parts, "路径越过工作区")
    part = root
    info = root.lstat()
    _ordinary(part, info)
    for component in path.relative_to(root).parts:
        require(stat.S_ISDIR(info.st_mode), "父路径必须为目录")
        require(
            ":" not in component and "\\" not in component and component.rstrip(". ") == component,
            "拒绝非规范文件名",
        )
        part = part / component
        try:
            info = part.lstat()
        except FileNotFoundError:
            if missing:
                return None
            raise MaintenanceError(f"缺少文件或目录 {path.relative_to(root)}") from None
        _ordinary(part, info)
    require(
        stat.S_ISDIR(info.st_mode)
        or (stat.S_ISREG(info.st_mode) and (shared or info.st_nlink == 1)),
        f"拒绝硬链接或非普通文件 {path.name}",
    )
    return info


@contextmanager
def exclusive():
    """只有实际写入才创建锁文件。Windows 和 POSIX 锁均在句柄关闭时释放。"""
    workspace()
    path = area_dir(".pitchside") / "maintenance.lock"
    checked(path, missing=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        require(os.path.samestat(os.fstat(lock.fileno()), checked(path)), "维护锁文件发生变化")
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise MaintenanceError("工作区已有维护操作，稍后重试") from None
        yield

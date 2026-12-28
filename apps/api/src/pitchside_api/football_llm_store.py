"""本机模型凭据，仅通过当前用户 DPAPI 持久化。与工作区及用途绑定。"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pitchside_ads.common.errors import WorkspaceError
from pitchside_ads.common.fileio import atomic_write_bytes
from pitchside_ads.common.paths import area_dir
from pitchside_api.errors import ApiError
from pitchside_api.football_inputs import local, regular


def _path() -> Path:
    try:
        path = local(area_dir("var") / "private" / "football-llm.dpapi")
    except WorkspaceError:
        raise ApiError(503, "工作区不可用，请先检查本机工作区设置") from None
    if path.exists():
        regular(path)
    return path


def _dpapi(data: bytes, path: Path, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise ApiError(503, "本机配置保存需要 Windows 用户加密服务，可改用服务端环境变量")

    import ctypes as ct
    from ctypes import wintypes as win

    class Blob(ct.Structure):
        _fields_ = [("size", win.DWORD), ("data", win.LPVOID)]

    # 保留输入缓冲区直至系统调用结束。禁止 UI 和机器级凭据共享。
    plain = ct.create_string_buffer(data)
    context = b"pitchside/football-llm/v1:" + os.fsencode(os.path.normcase(path))
    scope = ct.create_string_buffer(context)
    source = Blob(len(data), ct.addressof(plain))
    entropy = Blob(len(context), ct.addressof(scope))
    output = Blob()
    crypt = ct.WinDLL("crypt32")
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    ptr = ct.POINTER(Blob)
    fn.argtypes = [ptr, win.LPVOID, ptr, win.LPVOID, win.LPVOID, win.DWORD, ptr]
    fn.restype = win.BOOL
    free = ct.WinDLL("kernel32").LocalFree
    free.argtypes = [win.LPVOID]
    free.restype = win.LPVOID
    try:
        if not fn(ct.byref(source), None, ct.byref(entropy), None, None, 1, ct.byref(output)):
            raise OSError("DPAPI failed")
        return ct.string_at(output.data, output.size)
    finally:
        ct.memset(plain, 0, len(data))
        if output.data:
            ct.memset(output.data, 0, output.size)
            free(output.data)


def read() -> tuple[str, str, str] | None:
    try:
        path = _path()
        if not path.exists():
            return None
        with path.open("rb") as f:
            data = f.read(16385)
        if not 0 < len(data) <= 16384:
            raise ValueError
        payload = json.loads(_dpapi(data, path, decrypt=True))
        if (
            not isinstance(payload, list)
            or len(payload) != 3
            or not all(isinstance(item, str) for item in payload)
        ):
            raise ValueError
        return tuple(payload)
    except (OSError, ValueError, RecursionError):
        raise ApiError(503, "本机模型配置无法解密或读取，请重新保存或清除") from None


def save(url: str, model: str, key: str) -> None:
    try:
        path = _path()
        encrypted = _dpapi(json.dumps([url, model, key]).encode(), path, decrypt=False)
        # atomic_write_bytes 的临时文件也不得跟随意外链接。
        tmp = local(path.with_name(f".{path.name}.{os.getpid()}.tmp"))
        if tmp.exists():
            raise ApiError(409, "模型配置写入位置已占用")
        atomic_write_bytes(path, encrypted)
    except OSError:
        raise ApiError(503, "无法加密或保存模型配置，原配置未更改") from None


def clear() -> None:
    try:
        _path().unlink(missing_ok=True)
    except OSError:
        raise ApiError(503, "无法清除本机模型配置") from None

"""足球 API 可选能力。只在一次请求中读取环境变量，导入不启动服务。"""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from ipaddress import ip_address
from urllib.parse import urlsplit

from fastapi import Request

from odp_api.errors import ApiError

_PREFIX = "ODP_FOOTBALL_"
_ROLES = ("read", "operate", "admin")


def _flag(name: str) -> bool | None:
    raw = os.getenv(_PREFIX + name + "_ENABLED", "0").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    return None


def _valid_key(value: str) -> bool:
    return 16 <= len(value) <= 512 and all("!" <= c <= "~" and c != "," for c in value)


def _keys() -> dict[str, str]:
    return {
        role: key
        for role in _ROLES
        if (key := os.getenv(_PREFIX + role.upper() + "_KEY")) is not None
    }


def _ready(keys: dict[str, str]) -> bool:
    return (
        bool(keys)
        and len(set(keys.values())) == len(keys)
        and all(_valid_key(k) for k in keys.values())
    )


def _single(request: Request, name: str) -> str | None:
    values = request.headers.getlist(name)
    if len(values) > 1:
        raise ApiError(403, "安全请求头不能重复")
    return values[0] if values else None


def _loopback(host: str) -> bool:
    try:
        address = ip_address(host)
        return (getattr(address, "ipv4_mapped", None) or address).is_loopback
    except ValueError:
        return False


def _origin(url: str, *, referer=False):
    """严格比较协议、主机、规范端口，拒绝用户信息和存在歧义的 URL。"""
    if any(not "!" <= c <= "~" for c in url) or "\\" in url:
        raise ValueError
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError
    if not referer and (parts.path or "?" in url or "#" in url):
        raise ValueError
    hostname = parts.hostname
    authority = f"[{hostname}]" if ":" in hostname else hostname
    if parts.port is not None:
        if not parts.port:
            raise ValueError
        authority += f":{parts.port}"
    if parts.netloc.lower() != authority or "%" in authority:
        raise ValueError
    return parts.scheme, hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _local(request: Request) -> None:
    peer = request.client.host if request.client else ""
    # Starlette 内存客户端的对端来自 ASGI scope，不取自请求头。
    test = peer == "testclient" and "http.response.debug" in request.scope.get("extensions", {})
    if not (test or _loopback(peer)) or any(
        name in ("forwarded", "x-real-ip") or name.startswith("x-forwarded-")
        for name in request.headers
    ):
        raise ApiError(403, "只允许直接连接本机服务")
    try:
        scheme = request.scope["scheme"]
        host = _single(request, "host") or ""
        current = _origin(f"{scheme}://{host}")
        if (
            current[1] != "localhost"
            and not _loopback(current[1])
            and not (test and current[1] == "testserver")
        ):
            raise ValueError
        for name in ("origin", "referer"):
            value = _single(request, name)
            if value is not None and _origin(value, referer=name == "referer") != current:
                raise ValueError
        if _single(request, "sec-fetch-site") not in (None, "same-origin", "none"):
            raise ValueError
    except (KeyError, ValueError):
        raise ApiError(403, "只允许本机同源请求") from None


def _role(role: str) -> None:
    if role not in _ROLES:
        raise ApiError(503, "授权级别未配置正确")


def authorize(request: Request, required: str = "read") -> str:
    """本机来源始终必查。授权开关关闭时本机桌面拥有完整功能。"""
    _role(required)
    _local(request)
    enabled = _flag("AUTH")
    if enabled is False:
        return "admin"
    keys = _keys()
    if enabled is None or not _ready(keys):
        raise ApiError(503, "本机授权配置不可用")
    supplied = _single(request, "x-api-key") or ""
    if not _valid_key(supplied):
        raise ApiError(401, "需要有效的本机访问密钥")
    match = [role for role, key in keys.items() if secrets.compare_digest(key, supplied)]
    if not match:
        raise ApiError(401, "需要有效的本机访问密钥")
    if _ROLES.index(match[0]) < _ROLES.index(required):
        raise ApiError(403, "当前权限不足")
    return match[0]


def require_role(required: str = "read") -> Callable[[Request], str]:
    """供 FastAPI 的 Depends 使用。"""
    _role(required)

    def dependency(request: Request) -> str:
        return authorize(request, required)

    return dependency


def service_status() -> dict[str, bool]:
    """只公开开关和配置可用性，不回显已配置角色或密钥。"""
    auth = _flag("AUTH")
    return {"auth_enabled": auth is not False, "auth_ready": auth is True and _ready(_keys())}

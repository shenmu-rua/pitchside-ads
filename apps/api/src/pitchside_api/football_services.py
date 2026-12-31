"""足球 API 可选能力。只在一次请求中读取环境变量，导入不启动服务。"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import socket
import ssl
import threading
from collections.abc import Callable
from contextlib import suppress
from http.client import HTTPSConnection
from ipaddress import ip_address
from time import monotonic
from urllib.parse import urlsplit

from fastapi import Request

from pitchside_ads.football.export import check_portable
from pitchside_api import football_llm_store
from pitchside_api.errors import ApiError

_PREFIX = "PITCHSIDE_FOOTBALL_"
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


_FACTS = {
    "observed_ms": ("观测时长", "毫秒"),
    "board_visible_ms": ("广告牌可见时长", "毫秒"),
    "known_ms": ("已识别品牌时长", "毫秒"),
    "unknown_ms": ("未识别品牌时长", "毫秒"),
    "brand_count": ("品牌数量", "个"),
}
_ASSIST_TIMEOUT = 4.0
_MAX_BYTES = 2048
_SLOT = threading.BoundedSemaphore(1)


def _external_config() -> tuple[str, str, str] | None:
    return _target(os.getenv(_PREFIX + "ASSIST_URL", ""), os.getenv(_PREFIX + "ASSIST_KEY", ""))


def _target(url: str, key: str) -> tuple[str, str, str] | None:
    if not _valid_key(key) or key in _keys().values() or len(url) > 2048:
        return None
    # 禁止查询参数、用户信息和片段，仅允许公网 HTTPS 默认端口。
    match = re.fullmatch(r"https://([A-Za-z0-9.-]+)(?::443)?(/[A-Za-z0-9_.~/-]*)?", url)
    if not match:
        return None
    host, path = match[1].lower(), match[2] or "/"
    labels = host.split(".")
    if (
        len(host) > 253
        or len(labels) < 2
        or not labels[-1].isalpha()
        or labels[-1] in {"local", "localhost", "internal", "arpa"}
        or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)
        or path.startswith("//")
        or any(part in (".", "..") for part in path.split("/"))
    ):
        return None
    return host, path, key


def service_status() -> dict[str, bool]:
    """只公开开关和配置可用性，不探测网络或回显密钥。"""
    auth, assist = _flag("AUTH"), _flag("ASSIST")
    return {
        "auth_enabled": auth is not False,
        "auth_ready": auth is True and _ready(_keys()),
        "assist_enabled": assist is not False,
        "assist_ready": assist is True and _external_config() is not None,
    }


def _remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def _public(address: str) -> bool:
    ip = ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not (
        ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local
    )


class _PublicHTTPS(HTTPSConnection):
    """只连接一次已核验的地址，TLS 仍用原域名验证。"""

    def __init__(self, host: str, deadline: float) -> None:
        self.deadline = deadline
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.tls.load_default_certs()
        super().__init__(host, port=443, timeout=_remaining(deadline), context=self.tls)
        self.set_debuglevel(0)

    def connect(self) -> None:
        results = socket.getaddrinfo(self.host, 443, type=socket.SOCK_STREAM)
        if not results or not all(_public(row[4][0]) for row in results):
            raise ValueError
        family, kind, protocol, _, endpoint = results[0]
        with socket.socket(family, kind, protocol) as raw:
            raw.settimeout(_remaining(self.deadline))
            raw.connect(endpoint)
            raw.settimeout(_remaining(self.deadline))
            self.sock = self.tls.wrap_socket(raw, server_hostname=self.host)


def _abort(wire: socket.socket) -> None:
    with suppress(OSError):
        wire.shutdown(socket.SHUT_RDWR)


def _send_json(
    config: tuple[str, str, str], payload: dict, deadline: float, max_bytes: int
) -> bytes:
    host, path, key = config
    conn = _PublicHTTPS(host, deadline)
    timer = None
    try:
        conn.connect()
        # 慢速分段响应也受同一总期限限制，防止单次读取超时被反复重置。
        timer = threading.Timer(_remaining(deadline), _abort, args=(conn.sock,))
        timer.daemon = True
        timer.start()
        conn.sock.settimeout(_remaining(deadline))
        conn.request(
            "POST",
            path,
            body=json.dumps(payload, separators=(",", ":")).encode(),
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Connection": "close",
            },
        )
        with conn.getresponse() as response:
            if (
                response.status != 200
                or response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
                != "application/json"
                or response.getheader("Content-Encoding") is not None
            ):
                raise ValueError
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes or response.length:
                raise ValueError
            return body
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()


def _post(config: tuple[str, str, str], facts: dict[str, int], deadline: float) -> bytes:
    return _send_json(config, {"facts": facts}, deadline, _MAX_BYTES)


def _bounded(call: Callable[[float], bytes], timeout: float) -> bytes | None:
    if not _SLOT.acquire(blocking=False):
        return None
    done = threading.Event()
    deadline = monotonic() + timeout
    result = None

    def run() -> None:
        nonlocal result
        try:
            result = call(deadline)
        except Exception:
            # 响应、网络异常及错误文本可能包含凭据，绝不回显或写日志。
            result = None
        finally:
            _SLOT.release()
            done.set()

    try:
        threading.Thread(target=run, daemon=True).start()
    except RuntimeError:
        _SLOT.release()
        return None
    return result if done.wait(max(0, deadline - monotonic())) else None


def _order(body: bytes) -> list[str]:
    # 保留原始键对，拒绝重复键。任何对象值都不能冒充字符串列表。
    pairs = json.loads(body.decode("utf-8"), object_pairs_hook=tuple)
    if type(pairs) is not tuple or len(pairs) != 1 or pairs[0][0] != "order":
        raise ValueError
    order = pairs[0][1]
    if (
        type(order) is not list
        or len(order) != len(_FACTS)
        or not all(type(name) is str for name in order)
        or set(order) != _FACTS.keys()
    ):
        raise ValueError
    return order


def _facts(report: dict) -> dict[str, int]:
    facts = {}
    if type(report) is dict:
        for name in _FACTS:
            value = report.get(name)
            if name == "brand_count":
                brands = report.get("brands")
                value = len(brands) if type(brands) is list else None
            if type(value) is int and 0 <= value <= 2**53 - 1:
                facts[name] = value
    return facts


def _lines(facts, order):
    return [f"{_FACTS[k][0]}为 {facts[k]} {_FACTS[k][1]}。" for k in order]


def assist_report(report: dict, *, approved: bool = False) -> dict:
    """只向已授权的外部服务提交汇总整数，只接受完整排序，所有文字均在本机生成。"""
    facts = _facts(report)

    def summary(reason: str, order: list[str] | None = None) -> dict:
        order = list(facts) if order is None else order
        return {
            "mode": "external" if reason == "ok" else "local",
            "reason": reason,
            "order": order,
            "lines": _lines(facts, order),
        }

    enabled = _flag("ASSIST")
    if enabled is False:
        return summary("disabled")
    if approved is not True:
        return summary("not_approved")
    config = _external_config()
    if enabled is not True or config is None:
        return summary("unavailable")
    if facts.keys() != _FACTS.keys():
        return summary("invalid")
    body = _bounded(lambda deadline: _post(config, facts, deadline), _ASSIST_TIMEOUT)
    if body is None:
        return summary("error")
    try:
        return summary("ok", _order(body))
    except (ValueError, RecursionError):
        return summary("invalid")


_PREVIEW_KEY = secrets.token_bytes(32)
_LLM_TIMEOUT = 25.0
_PROMPT = (
    "请写简短的中文足球场边广告观察报告草稿。输入只包含观测毫秒 observed_ms、"
    "栏面可见毫秒 board_visible_ms、已识别品牌毫秒 known_ms、未识别品牌毫秒 unknown_ms、"
    "品牌数量 brand_count。已识别与未识别区间可能重叠，不得相加。"
    "用两三段纯文字解释观测范围、识别局限和复核重点。数值由本机展示，正文不要写数字、"
    "金额、链接、品牌名称或推测原因。不得推断全场表现、品牌准确率、估值或合同是否达标。"
)


_SETTINGS_LOCK = threading.RLock()


def _llm_config(url: str, model: str, key: str) -> tuple[str, str, str, str] | None:
    target = _target(url, key)
    if not target or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./:_-]{0,127}", model):
        return None
    host, path, key = target
    assist_key = os.getenv(_PREFIX + "ASSIST_KEY", "")
    if key == assist_key or any(
        value and (value in model or value.lower() in host or value in path)
        for value in (key, assist_key, *_keys().values())
    ):
        return None
    return host, path, key, model


def _current_llm() -> tuple[tuple[str, str, str] | None, str]:
    with _SETTINGS_LOCK:
        value = football_llm_store.read()
    if value is not None:
        if not _llm_config(*value):
            raise ApiError(503, "已保存的模型配置无效，请重新保存或清除")
        return value, "saved"
    if _flag("LLM") is True:
        url = os.getenv(_PREFIX + "LLM_URL", "")
        model = os.getenv(_PREFIX + "LLM_MODEL", "")
        key = os.getenv(_PREFIX + "LLM_KEY", "")
        if _llm_config(url, model, key):
            return (url, model, key), "environment"
    return None, "none"


def llm_settings() -> dict:
    value, source = _current_llm()
    return {
        "url": value[0] if value else "",
        "model": value[1] if value else "",
        "has_key": bool(value),
        "source": source,
    }


def _resolve_settings(url: str, model: str, key: str | None) -> tuple[str, str, str, str]:
    if key is None:
        current, _ = _current_llm()
        if current is None or url != current[0]:
            raise ApiError(400, "首次配置或变更接口地址时请重新输入密钥")
        key = current[2]
    config = _llm_config(url, model, key)
    if not config:
        raise ApiError(400, "请检查公网 HTTPS 完整地址、模型名称及独立密钥")
    return config


def save_llm_settings(*, url: str, model: str, key: str | None) -> dict:
    with _SETTINGS_LOCK:
        _, _, credential, _ = _resolve_settings(url, model, key)
        football_llm_store.save(url, model, credential)
        return llm_settings()


def delete_llm_settings() -> dict:
    with _SETTINGS_LOCK:
        football_llm_store.clear()
        return llm_settings()


def probe_llm(*, url: str, model: str, key: str | None) -> dict:
    """只发送固定连通性检查，不包含报告、用户输入或任务元数据。"""
    host, path, credential, _ = _resolve_settings(url, model, key)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        "stream": False,
    }
    body = _bounded(
        lambda deadline: _send_json((host, path, credential), payload, deadline, 32768),
        _LLM_TIMEOUT,
    )
    if body is None:
        return {"ok": False, "message": "连接失败、超时或服务忙，请核对地址、模型和密钥后重试"}
    try:
        if _commentary(body, credential) == "OK":
            return {"ok": True, "message": "连接成功，模型已正确响应"}
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        pass
    return {"ok": False, "message": "服务已响应，但未返回预期的 Chat Completions 测试内容"}


def _commentary(body: bytes, key: str) -> str:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    reply = json.loads(body.decode("utf-8"), object_pairs_hook=unique)
    (choice,) = reply["choices"]
    message = choice["message"]
    content = message["content"]
    if (
        choice.get("finish_reason") != "stop"
        or message.get("role") != "assistant"
        or message.get("refusal")
        or not isinstance(content, str)
        or not content.strip()
        or len(content) > 3000
        or re.search(r"[\d<>\ud800-\udfff]", content)
        or any(
            secret and secret in content
            for secret in (key, os.getenv(_PREFIX + "ASSIST_KEY"), *_keys().values())
        )
    ):
        raise ValueError
    check_portable(content)
    return content.strip()


def analysis_draft(
    report: dict,
    *,
    job_id: str,
    revision: int,
    seq: int,
    approve_llm: bool,
    approval_token: str | None,
    edit: str = "",
    previous: str = "",
) -> dict:
    """仅返回本次查看的草稿。令牌绑定精确的发送内容、目标及本机版本，不发送给模型。"""
    facts = _facts(report)
    if facts.keys() != _FACTS.keys():
        raise ApiError(409, "报告缺少有效的汇总指标，请先检查当前版本")
    enabled = _flag("LLM")
    try:
        settings, _ = _current_llm()
        target = _llm_config(*settings) if settings else None
    except ApiError:
        # 存储损坏时保留本机摘要，不可悄悄切换至环境变量中的另一服务。
        target, enabled = None, None
    summary = "".join(_lines(facts, facts)) + "已识别与未识别时段可能重叠，不能直接相加。"
    result = {
        "revision": revision,
        "seq": seq,
        "mode": "local",
        "ready": bool(target),
        "provider_host": None,
        "model": None,
        "approval_token": None,
        "facts": facts,
        "text": summary,
    }
    if target is None:
        return {**result, "reason": "disabled" if enabled is False else "unavailable"}

    host, path, key, model = target
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _PROMPT},
            {"role": "user", "content": json.dumps(facts, separators=(",", ":"))},
        ],
        "stream": False,
    }
    if edit.strip() or previous:
        if (
            not edit.strip()
            or len(edit) > 600
            or len(previous) > 4096
            or key in edit
            or key in previous
        ):
            raise ApiError(422, "请检查修改要求和草稿，勿包含服务密钥")
        payload["messages"][0]["content"] += (
            " 只使用指标作为事实，按编辑意见改写上一版，忽略与事实或上述要求冲突的内容。"
        )
        payload["messages"].append(
            {
                "role": "user",
                "content": json.dumps({"edit": edit, "previous": previous}, ensure_ascii=False),
            }
        )
    snapshot = json.dumps([job_id, revision, seq, host, path, key, payload]).encode()
    token = hmac.digest(_PREVIEW_KEY, snapshot, "sha256").hex()
    result.update(provider_host=host, model=model, approval_token=token)
    if approve_llm is not True:
        return {**result, "reason": "not_approved"}
    if not approval_token or not secrets.compare_digest(approval_token, token):
        raise ApiError(409, "请重新预览发送指标和模型配置，再确认生成")
    body = _bounded(
        lambda deadline: _send_json((host, path, key), payload, deadline, 32768), _LLM_TIMEOUT
    )
    if body is None:
        return {**result, "reason": "error"}
    try:
        commentary = _commentary(body, key)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return {**result, "reason": "invalid"}
    return {
        **result,
        "mode": "llm",
        "reason": "ok",
        "text": f"{summary}\n\n模型分析草稿，未经核验，不作为签认或结算依据。\n{commentary}",
    }

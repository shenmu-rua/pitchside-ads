"""请求体大小上限（D9-web 第 10 节：上传大小有上限）。

在读请求体之前先看 Content-Length：超过就直接回 413，不让几个 GB 的东西先写进临时文件。
浏览器上传文件时都会带 Content-Length；没有带的（分块传输），边读边数，超过就中止。
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from pitchside_api.config import MB
from pitchside_api.errors import ApiError

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]
DEFAULT_LIMIT = 1 * MB  # 其余接口只收小小的 JSON


class BodyTooLarge(ApiError):
    """请求体超过上限。"""

    def __init__(self, limit: int) -> None:
        super().__init__(
            413,
            f"上传的内容超过 {limit // MB} MB 的上限",
            hint="减少文件数量，或者分几次上传",
        )


class BodyLimit:
    """ASGI 中间件：按路径限制请求体大小。

    Args:
        app: 下一层应用。
        limits: {(方法, 路径): 字节数}；不在表里的请求用 DEFAULT_LIMIT。
    """

    def __init__(self, app: ASGIApp, limits: dict[tuple[str, str], int]) -> None:
        self.app, self.limits = app, limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.limits.get((scope["method"], scope["path"].rstrip("/")), DEFAULT_LIMIT)
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            await _reject(send, BodyTooLarge(limit))
            return
        seen = 0

        async def counted() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise BodyTooLarge(limit)
            return message

        await self.app(scope, counted, send)


async def _reject(send: Send, error: ApiError) -> None:
    body = json.dumps({"message": error.message, "hint": error.hint}, ensure_ascii=False).encode()
    await send(
        {
            "type": "http.response.start",
            "status": error.status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})

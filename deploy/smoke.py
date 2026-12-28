"""Web 端冒烟测试（D10，FR-DP11）：服务起好以后，从外面按使用者的路线走一遍。只用标准库，宿主机上直接运行：

    python deploy/smoke.py                                         默认检查 http://127.0.0.1:8000
    python deploy/smoke.py --require-model --expect-tz Asia/Shanghai   验收：必须有模型，记录时间的时区必须对

没有模型时：检查健康、页面、出错格式，以及检测接口返回 503 与 {message, hint}。
有模型时：再上传一张图，取回画好的图与历史详情，核对记录时间的时区。
注意：有模型时会真的写一条历史记录（文件名 pitchside-smoke.png），不要对正式环境随手运行。
全部通过退出码 0；任何一项不通过退出码 1。
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib
from datetime import datetime, timedelta

API = "/api/v1"
SMOKE_FILE = "pitchside-smoke.png"


class SmokeError(Exception):
    """某一项检查没有通过。"""


def say(text: str) -> None:
    """输出一行（这是给人看的脚本，不配置日志）。"""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def check(condition: bool, what: str) -> None:
    """条件不成立就算这一项没有通过。"""
    if not condition:
        raise SmokeError(what)


def request(
    base: str, path: str, *, data: bytes | None = None, headers: dict | None = None, timeout=30
) -> tuple[int, dict[str, str], bytes]:
    """发一个请求，返回（状态码、响应头、响应体）；4xx、5xx 也照常返回，不抛异常。"""
    req = urllib.request.Request(base + path, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def png(width: int = 64, height: int = 48, rgb: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    """造一张纯色 PNG（不需要 Pillow）。"""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def multipart(field: str, filename: str, content: bytes, content_type: str) -> tuple[bytes, str]:
    """一个文件字段的 multipart/form-data 请求体，返回（请求体、Content-Type）。"""
    boundary = uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    body = head + content + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def wait_healthy(base: str, timeout: float) -> dict:
    """等健康检查通过（服务可能还在启动），返回健康检查的内容。"""
    deadline = time.monotonic() + timeout
    while True:
        try:
            status, _, body = request(base, f"{API}/health", timeout=5)
            if status == 200:
                return json.loads(body)
        except OSError:
            pass  # 还没开始监听
        if time.monotonic() > deadline:
            raise SmokeError(
                f"{timeout:.0f} 秒内健康检查没有通过：服务没起来，看 docker compose logs web"
            )
        time.sleep(2)


def expect_error(status: int, body: bytes, wanted: int, what: str) -> dict:
    """出错响应：状态码对，响应体是 {message, hint}。"""
    check(status == wanted, f"{what}：期望状态码 {wanted}，实际 {status}")
    data = json.loads(body)
    check(
        isinstance(data.get("message"), str) and bool(data["message"]) and "hint" in data,
        f"{what}：出错响应不是 {{message, hint}}：{data}",
    )
    return data


def expected_offset(args: argparse.Namespace) -> timedelta | None:
    """记录时间应有的时区偏移；没要求时为 None。"""
    if args.expect_utc_offset:
        text = args.expect_utc_offset
        sign = -1 if text.startswith("-") else 1
        hours, _, minutes = text.lstrip("+-").partition(":")
        return sign * timedelta(hours=int(hours), minutes=int(minutes or 0))
    if args.expect_tz:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            return datetime.now(ZoneInfo(args.expect_tz)).utcoffset()
        except ZoneInfoNotFoundError as exc:
            raise SmokeError(
                f"这台电脑查不到时区 {args.expect_tz}（Windows 上需要 tzdata 包），"
                "改用 --expect-utc-offset +08:00"
            ) from exc
    return None


def detect_one(base: str, offset: timedelta | None) -> None:
    """上传一张图，取回画好的图与历史详情，核对记录时间的时区。"""
    body, content_type = multipart("file", SMOKE_FILE, png(), "image/png")
    status, _, raw = request(
        base, f"{API}/detections", data=body, headers={"Content-Type": content_type}, timeout=60
    )
    check(status == 201, f"单图检测：期望 201，实际 {status}：{raw[:300]!r}")
    record = json.loads(raw)
    fields_ok = bool(record.get("id")) and isinstance(record.get("detections"), list)
    check(fields_ok, "单图检测：结果缺字段")
    created = datetime.fromisoformat(record["created_at"])
    check(created.utcoffset() is not None, f"记录时间没有时区：{record['created_at']}")
    if offset is not None:
        check(
            created.utcoffset() == offset,
            f"记录时间的时区是 {created.utcoffset()}，期望 {offset}：检查 .env 里的 TZ",
        )
    say(f"✓ 单图检测：{len(record['detections'])} 个框，记录时间 {record['created_at']}")
    status, headers, image = request(base, record["rendered_url"])
    content = {k.lower(): v for k, v in headers.items()}.get("content-type", "")
    check(status == 200 and content.startswith("image/") and image, "取不回画好的图")
    status, _, raw = request(base, f"{API}/records/{record['id']}")
    check(status == 200 and json.loads(raw)["id"] == record["id"], "历史里查不到刚才的记录")
    say("✓ 画好的图与历史详情")


def run(args: argparse.Namespace) -> None:
    """按顺序走一遍；任何一项不通过就抛 SmokeError。"""
    base = args.base.rstrip("/")
    offset = expected_offset(args)
    health = wait_healthy(base, args.timeout)
    model = health.get("current_model")
    say(f"✓ 健康检查：pitchside-api {health.get('version')}，核心库 {health.get('core_version')}")
    if not args.no_web:
        status, _, page = request(base, "/")
        page_ok = status == 200 and b"<html" in page.lower()
        check(page_ok, f"首页没有返回前端页面（状态码 {status}）")
        say("✓ 前端页面")
    status, _, body = request(base, f"{API}/no-such-endpoint")
    expect_error(status, body, 404, "不存在的接口")
    say("✓ 出错响应是 {message, hint}")
    if model:
        say(f"  当前模型：{model.get('display_name')}（后端 {model.get('backend')}）")
        detect_one(base, offset)
        return
    check(not args.require_model, "没有可用的模型：工作区里要有阈值齐全的模型（见 README）")
    body, content_type = multipart("file", SMOKE_FILE, png(), "image/png")
    status, _, raw = request(
        base, f"{API}/detections", data=body, headers={"Content-Type": content_type}
    )
    expect_error(status, raw, 503, "没有模型时的单图检测")
    say("✓ 没有模型：检测接口返回 503 与提示（检测本身没查；加 --require-model 要求必须有模型）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pitchside Ads Web 端冒烟测试（只用标准库）")
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="服务地址")
    parser.add_argument("--timeout", type=float, default=120, help="等服务健康最多多少秒")
    parser.add_argument("--require-model", action="store_true", help="必须有可用的模型")
    parser.add_argument("--expect-tz", help="记录时间应属的时区，例如 Asia/Shanghai")
    parser.add_argument("--expect-utc-offset", help="记录时间应有的 UTC 偏移，例如 +08:00")
    parser.add_argument("--no-web", action="store_true", help="后端没有提供前端页面时跳过页面检查")
    args = parser.parse_args(argv)
    try:
        run(args)
    except SmokeError as exc:
        say(f"✗ {exc}")
        return 1
    say("冒烟测试通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())

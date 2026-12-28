"""启动 Web 后端：命令 pitchside-api。

    pitchside-api                      启动，默认只监听 127.0.0.1:8000（NG-03：没有登录）
    pitchside-api --web apps/web/dist  同时提供前端页面，只开一个进程
    pitchside-api openapi -o FILE      把接口文档写进文件（前端据此生成 TypeScript 类型，不需要工作区）
    pitchside-api backup -o DIR        备份数据库与图片（服务运行时也可以，D10）
    pitchside-api restore SRC [--yes]  把备份恢复到还没有 Web 端数据的工作区；不加 --yes 只核对

应用的入口只有这一个文件配置日志、解析参数；其余模块只用 logging.getLogger(__name__)。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import atomic_write_text
from pitchside_ads.common.logs import add_file_handler, setup_logging
from pitchside_ads.common.paths import ENV_HOME, area_dir, clear_cache, get_workspace
from pitchside_api import __version__
from pitchside_api.backup import create_backup, plan_restore, restore
from pitchside_api.batches import BatchRunner
from pitchside_api.config import DEFAULT_HOST, DEFAULT_PORT, MAX_IMAGE_BYTES, MB, ApiConfig
from pitchside_api.db import api_dir
from pitchside_api.errors import install_error_handlers
from pitchside_api.football_jobs import FootballJobs
from pitchside_api.football_playback import FootballPlayback
from pitchside_api.football_routes import router as football_router
from pitchside_api.limits import BodyLimit
from pitchside_api.routes import router
from pitchside_api.state import AppState

logger = logging.getLogger(__name__)
API_PREFIX = "/api/v1"  # IF-APP-01：所有接口以 /api/v1/ 开头


def create_app(config: ApiConfig | None = None) -> FastAPI:
    """创建应用。只登记接口，不碰工作区：工作区、数据库、模型在启动时（lifespan）才打开。"""
    config = config or ApiConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = AppState.open(config)
        runner = BatchRunner(state)
        try:
            football = FootballJobs(
                area_dir("var") / "football", max_upload_bytes=config.max_football_bytes
            )
            app.state.football = football
            try:
                app.state.playback = FootballPlayback(football)
                runner.start()
                app.state.pitchside, app.state.batches = state, runner
                try:
                    yield
                finally:
                    app.state.playback.close()
                    runner.stop()
            finally:
                football.close()
        finally:
            state.close()

    app = FastAPI(
        title="场边视界 · 本机分析服务",
        version=__version__,
        description="本机足球录像、直播任务、证据复核和合同发布。保留平台检测、历史与统计接口。",
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=f"{API_PREFIX}/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    install_error_handlers(app)
    app.include_router(router, prefix=API_PREFIX)
    app.include_router(football_router, prefix=API_PREFIX)
    app.add_middleware(
        BodyLimit,
        limits={
            ("POST", f"{API_PREFIX}/detections"): MAX_IMAGE_BYTES + MB,  # 多给 1 MB：表单本身的开销
            ("POST", f"{API_PREFIX}/batches"): config.max_batch_bytes,
            ("POST", f"{API_PREFIX}/football/jobs"): config.max_football_bytes + MB,
            ("POST", f"{API_PREFIX}/football/verify"): 128 * MB,
        },
    )
    if config.web_dir is not None:
        # 前端页面：放在接口之后登记，/api/ 下的地址先由接口处理；没有的接口仍然返回 {message, hint}
        app.mount("/", StaticFiles(directory=config.web_dir, html=True), name="web")
    return app


def openapi_document() -> dict[str, Any]:
    """接口文档（OpenAPI）。生成它不需要工作区。"""
    return create_app().openapi()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pitchside-api", description="启动 Pitchside Ads 本机分析服务，管理检测记录和备份"
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="监听地址（默认只监听本机）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="端口（默认 8000）")
    parser.add_argument(
        "--workspace", type=Path, help=f"工作区目录（默认按 {ENV_HOME} 或从代码位置向上找）"
    )
    parser.add_argument(
        "--alarm-class", default="board", help="关注类别，足球场边广告栏默认为 board"
    )
    parser.add_argument(
        "--web", type=Path, help="前端构建结果目录（apps/web/dist），由后端一并提供页面"
    )
    parser.add_argument("--max-batch-mb", type=int, default=1024, help="一次批量上传最多多少 MB")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="显示调试信息")
    sub = parser.add_subparsers(dest="command")
    doc = sub.add_parser("openapi", help="把接口文档写进文件（不需要工作区）")
    doc.add_argument(
        "-o", "--out", type=Path, required=True, help="输出文件，例如 apps/web/openapi.json"
    )
    backup = sub.add_parser("backup", help="备份 Web 端的数据（数据库与图片）；服务运行时也可以")
    backup.add_argument(
        "-o", "--out", type=Path, required=True, help="备份目录（在工作区以外），例如 /backups"
    )
    rest = sub.add_parser("restore", help="把备份恢复到一个还没有 Web 端数据的工作区")
    rest.add_argument(
        "source", type=Path, help="备份目录，例如 /backups/pitchside-api-20261215-020000"
    )
    rest.add_argument("--yes", action="store_true", help="真正执行；不加时只核对并列出将要做什么")
    return parser


def main(argv: list[str] | None = None) -> int:
    """pitchside-api 命令的入口。"""
    args = _parser().parse_args(argv)
    setup_logging(args.verbose)
    _show_app_logs()
    if args.command == "openapi":
        text = json.dumps(openapi_document(), ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(args.out, text)
        logger.info("接口文档已写入 %s", args.out)
        return 0
    if args.web is not None and not (args.web / "index.html").is_file():
        logger.error("%s 里没有 index.html", args.web)
        logger.error("提示：先在 apps/web 里执行 npm ci 和 npm run build，再用 --web apps/web/dist")
        return 1
    if args.workspace:
        os.environ[ENV_HOME] = str(args.workspace.expanduser().resolve())
        clear_cache()
    try:
        workspace = (
            get_workspace()
        )  # 先找工作区：找不到时给出说明和提示，而不是一大段启动失败的堆栈
    except PitchsideError as exc:
        logger.error("%s", exc.message)
        if exc.hint:
            logger.error("提示：%s", exc.hint)
        return 1
    if args.command in ("backup", "restore"):
        return _backup_command(args)
    log_dir = api_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    add_file_handler(
        log_dir / "api.log"
    )  # 警告、错误和核心库的调试信息（含堆栈）写进文件，500 的提示指向这里
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("监听 %s：内网里的其他电脑也能访问，而 Web 端没有登录（NG-03）", args.host)
    config = ApiConfig(
        host=args.host,
        port=args.port,
        alarm_class=args.alarm_class,
        web_dir=args.web,
        max_batch_bytes=args.max_batch_mb * MB,
    )
    import uvicorn  # 只有真正启动时才需要

    logger.info(
        "工作区 %s；接口文档 http://%s:%d%s/docs", workspace, args.host, args.port, API_PREFIX
    )
    uvicorn.run(create_app(config), host=args.host, port=args.port)
    return 0


def _backup_command(args: argparse.Namespace) -> int:
    """pitchside-api backup / restore（D10）：出错时只显示说明与提示，不显示堆栈。"""
    try:
        if args.command == "backup":
            info = create_backup(args.out)
            logger.info(
                "备份完成：%s（记录 %d 条，图片 %d 张，%.1f MB）",
                info.path,
                info.records,
                info.images,
                info.size / MB,
            )
            return 0
        plan = plan_restore(args.source)
        logger.info(
            "核对通过：%s → %s（记录 %d 条，图片 %d 张，%.1f MB，表结构版本 %d）",
            plan.source,
            plan.target,
            plan.records,
            len(plan.files) - 1,
            plan.size / MB,
            plan.schema_version,
        )
        if not args.yes:
            logger.info("只做了核对，没有改动任何文件；确认无误后加 --yes 执行")
            return 0
        restore(plan)
        logger.info("恢复完成：启动 pitchside-api 即可使用")
        return 0
    except PitchsideError as exc:
        logger.error("%s", exc.message)
        if exc.hint:
            logger.error("提示：%s", exc.hint)
        return 1


def _show_app_logs() -> None:
    """核心库的日志配置只放行 pitchside_ads 自己的一般信息；Web 后端的一般信息另挂一个处理器写到标准错误。

    警告及以上仍交给核心库装好的处理器（标准错误、日志文件），这里只管一般信息，免得同一条警告出现两遍。
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)
    handler.addFilter(lambda record: record.levelno < logging.WARNING)
    handler.setFormatter(logging.Formatter("%(message)s"))
    app_logger = logging.getLogger("pitchside_api")
    app_logger.setLevel(logging.DEBUG)
    app_logger.addHandler(handler)

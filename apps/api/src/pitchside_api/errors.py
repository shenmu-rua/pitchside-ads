"""出错响应（FR-W10、IF-APP-03）：一律是 JSON {message, hint}，前端原样显示给使用者。

- 核心库的 PitchsideError（使用者能处理的错误）：说明和提示原样转出；状态码按错误类型定（找不到 404，条件不满足 409，其余 400）。
- 后端自己判断出的问题（文件太大、不是图片、还没有模型……）：抛 ApiError，带状态码。
- 参数格式不对（FastAPI 校验）：422，说明哪个参数不对。
- 其他异常是程序缺陷：500，只说“后端出错”，完整堆栈写进日志，不把堆栈交给浏览器。
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from pitchside_ads.common.errors import PitchsideError, RunNotFoundError
from pitchside_ads.models.catalog import ExportNotFoundError, ModelNotFoundError
from pitchside_ads.models.predictor import PredictorUnavailableError
from pitchside_api.football_acceptance import AcceptanceDenied
from pitchside_api.football_store import StoreConflict, StoreNotFound
from pitchside_api.schemas import ErrorBody

logger = logging.getLogger(__name__)

# 核心库错误 → 状态码。按顺序找第一个匹配的；都不匹配时是 400
STATUS_BY_ERROR: tuple[tuple[type[PitchsideError], int], ...] = (
    (StoreNotFound, 404),
    (StoreConflict, 409),
    (AcceptanceDenied, 403),
    (ModelNotFoundError, 404),
    (RunNotFoundError, 404),
    (PredictorUnavailableError, 409),
    (ExportNotFoundError, 409),
)

# 写进接口文档：前端据此知道出错时响应体的格式
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorBody, "description": text}
    for code, text in (
        (400, "请求不对，按提示修改"),
        (404, "找不到"),
        (409, "当前状态下不能这样做（例如模型没有阈值）"),
        (413, "上传的内容太大"),
        (415, "不是能检测的图片"),
        (422, "参数格式不对"),
        (503, "暂时不能处理（例如还没有可用的模型）"),
    )
}


class ApiError(Exception):
    """后端自己判断出的问题：带状态码、说明和提示。"""

    def __init__(self, status: int, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.hint = status, message, hint


def status_of(exc: PitchsideError) -> int:
    """核心库错误对应的状态码。"""
    return next((code for kind, code in STATUS_BY_ERROR if isinstance(exc, kind)), 400)


def _body(status: int, message: str, hint: str | None) -> JSONResponse:
    return JSONResponse(ErrorBody(message=message, hint=hint).model_dump(), status_code=status)


def _validation_message(errors: list[dict[str, Any]]) -> str:
    """FastAPI 的校验错误 → 一句中文：哪个参数、什么问题（只说第一个）。"""
    if not errors:
        return "请求参数不对"
    first = errors[0]
    where = ".".join(
        str(part) for part in first.get("loc", ()) if part not in ("body", "query", "path")
    )
    what = "缺少这一项" if first.get("type") == "missing" else first.get("msg", "")
    more = f"（另有 {len(errors) - 1} 处）" if len(errors) > 1 else ""
    return f"请求参数不对：{where or '请求'}：{what}{more}"


def install_error_handlers(app: FastAPI) -> None:
    """登记出错处理：所有出错响应都是 {message, hint}。"""

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _body(exc.status, exc.message, exc.hint)

    @app.exception_handler(PitchsideError)
    async def _pitchside_error(request: Request, exc: PitchsideError) -> JSONResponse:
        return _body(status_of(exc), exc.message, exc.hint)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path.startswith("/api/v1/football/"):
            return _body(422, "核验请求字段或取值不符合接口要求", "核对任务、时间范围和版本后重试")
        return _body(
            422, _validation_message(list(exc.errors())), "对照接口文档 /api/v1/docs 检查参数"
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if isinstance(
            exc.__cause__, ApiError
        ):  # 读请求体时出的问题（例如超过上限），FastAPI 包成了 400
            return _body(exc.__cause__.status, exc.__cause__.message, exc.__cause__.hint)
        if exc.status_code == 404:
            return _body(404, f"没有这个接口：{request.url.path}", "接口列表见 /api/v1/docs")
        if exc.status_code == 405:
            return _body(
                405, f"{request.url.path} 不支持 {request.method}", "接口列表见 /api/v1/docs"
            )
        return _body(exc.status_code, str(exc.detail), None)

    @app.exception_handler(Exception)
    async def _bug(request: Request, exc: Exception) -> JSONResponse:
        logger.error("处理 %s %s 时出错", request.method, request.url.path, exc_info=exc)
        return _body(
            500, f"后端出错：{type(exc).__name__}", "完整的出错信息在后端的日志里（var/api/logs/）"
        )

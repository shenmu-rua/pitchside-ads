"""接口（D9-web 第 7 节）：只做三件事：取参数、调用别的模块、组装响应。不写检测逻辑。

处理函数用 def（不是 async def）：检测、读写数据库都是阻塞的，FastAPI 会把它们放进线程池，
不会卡住别的请求；预测本身由检测器加锁串行。
"""

from __future__ import annotations

from datetime import date
from importlib.metadata import version
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response

from pitchside_ads.models.catalog import find_model
from pitchside_api import __version__
from pitchside_api.batches import BatchRunner
from pitchside_api.catalog import THRESHOLD_HINT, backend_options, missing_thresholds, model_infos
from pitchside_api.config import MAX_BATCH_IMAGES, MAX_IMAGE_BYTES
from pitchside_api.errors import ERROR_RESPONSES, ApiError
from pitchside_api.history import (
    MAX_EXPORT_ROWS,
    RECORD_HEADER,
    Filters,
    record_row,
    stats_range,
    summarize,
    to_csv,
)
from pitchside_api.records import detect_and_record, to_record
from pitchside_api.schemas import (
    BatchCreated,
    BatchStatus,
    CurrentModel,
    Health,
    Limits,
    ModelInfo,
    Record,
    RecordedModel,
    RecordPage,
    StatPoint,
    SwitchModel,
)
from pitchside_api.state import AppState, get_state
from pitchside_api.storage import resolve

router = APIRouter(responses=ERROR_RESPONSES)
State = Annotated[AppState, Depends(get_state)]


def get_batches(request: Request) -> BatchRunner:
    """批量任务的执行者（启动时创建）。"""
    return request.app.state.batches


Batches = Annotated[BatchRunner, Depends(get_batches)]


@router.get("/health", response_model=Health, tags=["系统"], summary="健康检查")
def health(state: State) -> Health:
    """后端在运行；顺带给出版本和当前模型。"""
    return Health(
        status="ok",
        version=__version__,
        core_version=version("pitchside-ads"),
        current_model=state.current_model(),
        limits=Limits(
            max_image_bytes=MAX_IMAGE_BYTES,
            max_batch_images=MAX_BATCH_IMAGES,
            max_batch_bytes=state.config.max_batch_bytes,
        ),
    )


# ---------------------------------------------------------------- 模型（FR-W9）
@router.get("/models", response_model=list[ModelInfo], tags=["模型"], summary="模型列表")
def list_all_models(state: State) -> list[ModelInfo]:
    """全部模型，新的在前。只读模型说明，不加载权重。"""
    model = state.detector.model
    return model_infos((model.ref, model.backend) if model else None)


@router.put("/models/current", response_model=CurrentModel, tags=["模型"], summary="切换当前模型")
def switch_model(body: SwitchModel, state: State) -> CurrentModel:
    """切换当前模型：阈值不齐、后端用不了时返回 409 和原因。已有的历史记录不变（FR-W7）。"""
    entry = find_model(body.ref)
    missing = missing_thresholds(entry)
    if missing:
        raise ApiError(
            409,
            f"模型 {entry.card.display_name} 没有 {'、'.join(missing)} 的推理阈值，不能用来检测",
            hint=THRESHOLD_HINT,
        )
    if body.backend:
        options = {b.name: b for b in backend_options(entry)}
        if body.backend not in options:
            raise ApiError(
                409,
                f"模型 {entry.card.display_name} 没有后端 {body.backend}",
                hint=f"可选的后端：{'、'.join(options) or '无'}",
            )
        if not options[body.backend].available:
            raise ApiError(409, f"后端 {body.backend} 用不了", hint=options[body.backend].reason)
    return state.switch_model(entry.card.ref, body.backend)


# ---------------------------------------------------------------- 单图检测（FR-W4）
@router.post(
    "/detections", response_model=Record, status_code=201, tags=["检测"], summary="单图检测"
)
def detect_one(file: UploadFile, state: State) -> Record:
    """上传一张 jpg 或 png（不超过 10 MB），返回检测结果和画好框的图的地址；同时写一条历史记录。"""
    data = file.file.read(MAX_IMAGE_BYTES + 1)  # 多读一个字节：读满了就是超过上限
    return detect_and_record(state, data, file.filename)


# ---------------------------------------------------------------- 批量检测（FR-W5）
@router.post(
    "/batches", response_model=BatchCreated, status_code=202, tags=["检测"], summary="批量检测"
)
def create_batch(files: list[UploadFile], batches: Batches) -> BatchCreated:
    """上传多张图（字段名都是 files），或者一个 zip；最多 500 张。立即返回任务编号，后台按顺序检测。"""
    return batches.submit(files)


@router.get("/batches/{batch_id}", response_model=BatchStatus, tags=["检测"], summary="批量进度")
def get_batch(batch_id: str, batches: Batches) -> BatchStatus:
    """进度（总数、已处理、失败）和每张图的结果。前端每秒查一次，任务结束后停止。"""
    return batches.status(batch_id)


# ---------------------------------------------------------------- 历史（FR-W6）
def history_filters(
    start: Annotated[
        date | None, Query(alias="from", description="开始日期（含），例如 2026-12-01")
    ] = None,
    end: Annotated[date | None, Query(alias="to", description="结束日期（含）")] = None,
    model: Annotated[str | None, Query(description="模型引用")] = None,
    violation: Annotated[
        bool | None, Query(description="只看违规（true）或只看不违规（false）")
    ] = None,
) -> Filters:
    """历史与导出共用的筛选条件。"""
    return Filters(start, end, model or None, violation)


HistoryFilters = Annotated[Filters, Depends(history_filters)]


@router.get("/records", response_model=RecordPage, tags=["历史"], summary="历史列表")
def list_records(
    filters: HistoryFilters,
    state: State,
    page: Annotated[int, Query(ge=1)] = 1,
    size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> RecordPage:
    """按时间范围、模型、是否违规筛选，分页，新的在前。"""
    total, rows = state.db.list_records(filters.where(), offset=(page - 1) * size, limit=size)
    return RecordPage(total=total, page=page, size=size, items=[to_record(r) for r in rows])


@router.get(
    "/records/models",
    response_model=list[RecordedModel],
    tags=["历史"],
    summary="历史里出现过的模型",
)
def recorded_models(state: State) -> list[RecordedModel]:
    """筛选用：模型后来删了，历史里也还能按它筛选。"""
    return [RecordedModel(**m) for m in state.db.recorded_models()]


@router.get("/records/{record_id}", response_model=Record, tags=["历史"], summary="历史详情")
def get_record(record_id: str, state: State) -> Record:
    """一条历史记录：检测当时的模型、阈值、告警类别、检测结果。"""
    return to_record(_row(state, record_id))


@router.get(
    "/images/{record_id}/{kind}",
    response_class=FileResponse,
    tags=["历史"],
    summary="原图或画好框的图",
    responses={200: {"content": {"image/jpeg": {}, "image/png": {}}}},
)
def get_image(record_id: str, kind: Literal["original", "rendered"], state: State) -> FileResponse:
    """前端只通过这个接口取图（FR-W11），不读工作区里的文件。图片不会再变，浏览器可以一直缓存。"""
    row = _row(state, record_id)
    path = resolve(row["original_path"] if kind == "original" else row["rendered_path"])
    media = "image/png" if path.suffix == ".png" else "image/jpeg"
    return FileResponse(
        path, media_type=media, headers={"Cache-Control": "private, max-age=31536000, immutable"}
    )


def _row(state: AppState, record_id: str) -> dict:
    row = state.db.get_record(record_id)
    if row is None:
        raise ApiError(404, f"没有编号为 {record_id} 的记录", hint="在“历史”页按时间查找")
    return row


# ---------------------------------------------------------------- 统计（FR-W8）
@router.get("/stats", response_model=list[StatPoint], tags=["统计"], summary="统计")
def stats(
    state: State,
    start: Annotated[date | None, Query(alias="from", description="默认 30 天前")] = None,
    end: Annotated[date | None, Query(alias="to", description="默认今天")] = None,
    model: Annotated[str | None, Query(description="模型引用")] = None,
    by: Literal["day", "week"] = "day",
) -> list[StatPoint]:
    """按天（或按周）的检测张数、违规张数、违规率。没有检测的日子也列出来，违规率为空。"""
    start, end = stats_range(start, end)
    daily = state.db.daily_counts(Filters(start, end, model or None).where())
    return summarize(daily, start, end, by)


# ---------------------------------------------------------------- 导出 CSV（FR-W16）
CSV_HEADERS = {"Content-Type": "text/csv; charset=utf-8"}


def _csv(text: str, name: str) -> Response:
    return Response(
        text, headers={**CSV_HEADERS, "Content-Disposition": f'attachment; filename="{name}"'}
    )


@router.get(
    "/exports/records.csv",
    response_class=Response,
    tags=["历史"],
    summary="导出历史（CSV）",
    responses={200: {"content": {"text/csv": {}}}},
)
def export_records(filters: HistoryFilters, state: State) -> Response:
    """筛选条件与历史列表相同；最多十万行。"""
    total, rows = state.db.list_records(filters.where(), offset=0, limit=MAX_EXPORT_ROWS + 1)
    if total > MAX_EXPORT_ROWS:
        raise ApiError(
            413,
            f"符合条件的记录有 {total} 条，超过 {MAX_EXPORT_ROWS} 条",
            hint="缩小时间范围再导出",
        )
    return _csv(to_csv(RECORD_HEADER, [record_row(r) for r in rows]), "records.csv")


@router.get(
    "/exports/stats.csv",
    response_class=Response,
    tags=["统计"],
    summary="导出统计（CSV）",
    responses={200: {"content": {"text/csv": {}}}},
)
def export_stats(
    state: State,
    start: Annotated[date | None, Query(alias="from")] = None,
    end: Annotated[date | None, Query(alias="to")] = None,
    model: str | None = None,
    by: Literal["day", "week"] = "day",
) -> Response:
    """筛选条件与统计相同。"""
    points = stats(state, start, end, model, by)
    rows = [[p.period, p.images, p.violations, "" if p.rate is None else p.rate] for p in points]
    return _csv(
        to_csv(["日期" if by == "day" else "周（星期一）", "检测张数", "违规张数", "违规率"], rows),
        "stats.csv",
    )

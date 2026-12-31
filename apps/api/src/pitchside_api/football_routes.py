"""本机核验工作台。对外只使用任务 ID、验证引用和原帧号。"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    Path,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from pitchside_api import football_schemas as spec
from pitchside_api import football_services as services
from pitchside_api.errors import ERROR_RESPONSES, ApiError
from pitchside_api.football_inquiry import FootballInquiry
from pitchside_api.football_jobs import FootballJobs
from pitchside_api.football_services import assist_report, authorize, require_role, service_status
from pitchside_api.football_trace import trace_acceptance

_BYTES = {
    "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}
}
_HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
_FOOTBALL_ERRORS = {
    **ERROR_RESPONSES,
    **{
        status: {**ERROR_RESPONSES[400], "description": title}
        for status, title in (
            (401, "缺少本机访问密钥"),
            (403, "来源、角色或签认身份不足"),
            (429, "队列已满"),
        )
    },
}


_BODY_LOOKUPS = {"inquire", "trace_publication"}
_LLM_SETTINGS = {"llm_settings", "save_llm_settings", "delete_llm_settings", "test_llm_settings"}


def _distinct(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


async def _body_lookup(request: Request) -> None:
    """先鉴权，再接收小型 JSON。拒绝会进入访问日志的 URL 参数和有歧义的正文。"""
    if request.query_params:
        raise ApiError(400, "查询条件请仅放在请求正文内")
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise ApiError(400, "查询只接受 JSON 正文")
    raw = await request.body()
    if len(raw) > 8192:
        raise ApiError(413, "查询正文不得超过 8192 字节")
    try:
        if not isinstance(json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct), dict):
            raise ValueError
    except (ValueError, RecursionError):
        raise ApiError(422, "请使用没有重复字段的 JSON 对象") from None


class PrivateRoute(APIRoute):
    """先鉴权，再读取或暂存请求体。身份和凭据不从 URL 接收。"""

    def get_route_handler(self) -> Callable:
        original = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            required = "read" if request.method == "GET" else "operate"
            if self.name in _LLM_SETTINGS or self.name in {
                "release",
                "source_file",
                "analysis_report",
                "submit_direct",
            }:
                required = "admin"
            if self.name in {"playback", "live_preview"}:
                required = "operate"
            if self.name == "verify_contract" or self.name in _BODY_LOOKUPS:
                required = "read"
            authorize(request, required)
            if self.name == "submit_direct" and (
                request.query_params
                or request.headers.get("x-pitchside-native") != "live"
                or any(h in request.headers for h in ("origin", "referer", "sec-fetch-site"))
            ):
                raise ApiError(403, "临时直播地址仅允许本机管理员从桌面端提交")
            if self.name in _LLM_SETTINGS:
                if request.query_params:
                    raise ApiError(400, "模型配置不接受查询参数")
                if any(h in request.headers for h in ("origin", "referer", "sec-fetch-site")):
                    raise ApiError(403, "请从本机桌面端管理模型配置")
            if self.name in _BODY_LOOKUPS or self.name in {
                "analysis_report",
                "save_llm_settings",
                "test_llm_settings",
            }:
                await _body_lookup(request)
            if any(
                k.lower() in {"credential", "token", "x-api-key", "api_key", "key", "authorization"}
                for k in request.query_params
            ):
                raise ApiError(400, "请勿在地址中传入凭据")
            response = await original(request)
            response.headers.update(_HEADERS)
            return response

        return guarded


router = APIRouter(
    prefix="/football", tags=["足球播出核验"], route_class=PrivateRoute, responses=_FOOTBALL_ERRORS
)
JobId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
Offset = Annotated[int, Query(ge=0, le=2**63 - 1)]
Positive = Annotated[int, Query(ge=1, le=2**31 - 1)]
Read = Annotated[str, Depends(require_role("read"))]
Token = Annotated[
    str | None,
    Header(
        alias="X-Football-Credential",
        max_length=512,
        description="当前操作者独立保管的验收凭据。未配置只允许无署名草稿。",
    ),
]


def _jobs(request: Request) -> FootballJobs:
    return request.app.state.football


Jobs = Annotated[FootballJobs, Depends(_jobs)]


def _identity(request: Request, credential: str | None) -> str:
    if len(request.headers.getlist("x-football-credential")) > 1:
        raise ApiError(403, "不能同时指定多份验收凭据")
    return credential or ""


@router.get("/llm-settings", summary="读取当前分析模型配置，不返回密钥")
def llm_settings() -> spec.LlmSettings:
    return spec.LlmSettings.model_validate(services.llm_settings())


@router.put("/llm-settings", summary="加密保存当前工作区的分析模型配置")
def save_llm_settings(body: spec.LlmSettingsInput) -> spec.LlmSettings:
    return spec.LlmSettings.model_validate(services.save_llm_settings(**body.model_dump()))


@router.delete("/llm-settings", summary="清除本机保存的配置，恢复服务环境设置")
def delete_llm_settings() -> spec.LlmSettings:
    return spec.LlmSettings.model_validate(services.delete_llm_settings())


@router.post("/llm-settings/test", summary="发送固定的无业务数据请求测试连接，不保存配置")
def test_llm_settings(body: spec.LlmSettingsInput) -> spec.LlmTestResult:
    return spec.LlmTestResult.model_validate(services.probe_llm(**body.model_dump()))


@router.get("/catalog", summary="查看可选模型、直播别名、功能开关和容量限制")
def catalog(jobs: Jobs, role: Read) -> spec.Catalog:
    return spec.Catalog(
        **jobs.catalog(),
        services={**service_status(), "vote_review": jobs.vote_review_enabled},
        role=role,
        acceptance_ready=jobs.acceptance.ready,
        recovered=jobs.recovered,
    )


@router.get("/jobs", summary="浏览本机任务和进度")
def jobs_index(
    jobs: Jobs,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Offset = 0,
    status: spec.State | None = None,
) -> spec.Tasks:
    return jobs.list_jobs(limit=limit, offset=offset, status=status)


@router.post("/jobs", status_code=202, summary="上传一份录像或诊断图片，按固定验证来源排队")
async def submit_file(
    request: Request,
    jobs: Jobs,
    file: Annotated[UploadFile, File(description="本地录像，或仅用于单帧诊断的图片")],
    options: Annotated[
        str, Form(max_length=131072, description="Selection 对象的 JSON 文本，与直播接口共用选项")
    ],
    gallery: Annotated[UploadFile | None, File(description="可选的本场品牌模板 ZIP")] = None,
) -> spec.Task:
    form = await request.form()
    expected = ["file", "gallery", "options"] if gallery else ["file", "options"]
    if sorted(k for k, _ in form.multi_items()) != expected:
        raise ApiError(400, "每次仅接收一份素材和一份分析配置")
    try:
        selection = spec.Selection.model_validate_json(options)
    except ValidationError:
        raise ApiError(422, "分析配置无效，请检查完整模型编号、采样率和规则字段") from None
    return await run_in_threadpool(
        jobs.submit_file,
        file.file,
        filename=file.filename or "",
        **({"mark_archive": gallery.file} if gallery else {}),
        **selection.model_dump(exclude_none=True),
    )


@router.post("/streams", status_code=202, summary="从本机允许的直播源启动任务")
def submit_stream(jobs: Jobs, body: spec.Stream) -> spec.Task:
    return jobs.submit_stream(**body.model_dump(exclude_none=True))


@router.post("/streams/direct", status_code=202, summary="本机管理员临时接入获准的直播直链")
async def submit_direct(
    request: Request,
    jobs: Jobs,
    address: Annotated[str, Form(max_length=2048)],
    options: Annotated[str, Form(max_length=131072)],
    gallery: Annotated[UploadFile | None, File()] = None,
) -> spec.Task:
    form = await request.form()
    expected = ["address", "gallery", "options"] if gallery else ["address", "options"]
    if sorted(k for k, _ in form.multi_items()) != expected:
        raise ApiError(400, "每次只接收一路直播及一份配置")
    try:
        selection = spec.Selection.model_validate_json(options)
    except ValidationError:
        raise ApiError(422, "直播分析配置无效") from None
    return await run_in_threadpool(
        jobs.submit_direct,
        address,
        mark_archive=gallery.file if gallery else None,
        **selection.model_dump(exclude_none=True),
    )


@router.get(
    "/jobs/{job_id}/live-preview",
    summary="正在处理的直播采样画面，768×432 RGB",
    response_class=Response,
    responses={
        200: {
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            }
        },
        204: {"description": "暂无直播画面"},
    },
)
def live_preview(jobs: Jobs, job_id: JobId) -> Response:
    pixels = jobs.live_preview(job_id)
    if pixels is None:
        return Response(status_code=204)
    return Response(pixels, media_type="application/octet-stream")


@router.get("/jobs/{job_id}", summary="查询进度")
def progress(jobs: Jobs, job_id: JobId) -> spec.Task:
    return jobs.get(job_id)


@router.get("/jobs/{job_id}/detail", summary="获取当前报告、模型配置、审计和已发布的归档")
def job_detail(jobs: Jobs, job_id: JobId) -> spec.Item:
    from pitchside_ads.football.exposure import segment_values

    # Do not send a second copy of the original observations or the full first report.
    detail = jobs.get(job_id, detail=True)
    return spec.Item.model_validate(
        dict(detail, segment_values=segment_values(detail.get("report") or {}))
    )


@router.post("/jobs/{job_id}/stop", summary="正常结束直播并保留已分析片段")
def stop_stream(jobs: Jobs, job_id: JobId) -> spec.Task:
    return jobs.stop(job_id)


@router.post("/jobs/{job_id}/cancel", summary="取消等待或运行中的分析，不发布报告")
def cancel_job(jobs: Jobs, job_id: JobId) -> spec.Task:
    return jobs.cancel(job_id)


@router.get("/jobs/{job_id}/frames", summary="按采样顺序读取源时间、面积、候选和证据索引")
def samples(
    jobs: Jobs, job_id: JobId, limit: Annotated[int, Query(ge=1, le=200)] = 100, offset: Offset = 0
) -> spec.Samples:
    return jobs.frames(job_id, limit=limit, offset=offset)


@router.get(
    "/jobs/{job_id}/frames/{frame_index}/{kind}",
    summary="按原始帧号读取已核对摘要的图片",
    responses={200: _BYTES},
    response_class=FileResponse,
)
def evidence(
    jobs: Jobs,
    job_id: JobId,
    frame_index: Annotated[int, Path(ge=0, le=2**63 - 1)],
    kind: Literal["original", "overlay", "mask"],
) -> FileResponse:
    selected = jobs.evidence(job_id, frame_index, kind)
    return FileResponse(selected, media_type="image/png" if kind == "mask" else "image/jpeg")


@router.get(
    "/jobs/{job_id}/playback",
    summary="限量读取同源临时预览，不修改归档或计时",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}},
            "headers": {
                "X-Playback-Meta": {
                    "description": "JSON 格式的定位结果、精度、摘要和用途限制，archival 始终为 false",
                    "schema": {"type": "string"},
                }
            },
        }
    },
)
def playback(
    request: Request,
    job_id: JobId,
    frame_index: Annotated[int, Query(ge=0, le=2**31 - 1)] | None = None,
    time_ms: Annotated[int, Query(ge=0, le=2**31 - 1)] | None = None,
    max_width: Annotated[int, Query(ge=64, le=1920)] = 1280,
) -> Response:
    params = request.query_params
    if len(params) != len(params.multi_items()) or set(params) - {
        "frame_index",
        "time_ms",
        "max_width",
    }:
        raise ApiError(400, "请只提交一组回放定位参数")
    frame = request.app.state.playback.frame(
        job_id, frame_index=frame_index, time_ms=time_ms, max_width=max_width
    )
    meta = json.dumps(frame.metadata(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return Response(frame.jpeg, media_type="image/jpeg", headers={"X-Playback-Meta": meta})


@router.get(
    "/jobs/{job_id}/source",
    summary="管理员取回已登记的原始文件",
    responses={200: _BYTES},
    response_class=FileResponse,
)
def source_file(jobs: Jobs, job_id: JobId) -> FileResponse:
    path = jobs.source(job_id)
    return FileResponse(
        path, media_type="application/octet-stream", filename=f"source-{job_id}{path.suffix}"
    )


@router.get("/jobs/{job_id}/revisions", summary="版本记录和修改理由")
def revisions(jobs: Jobs, job_id: JobId) -> list[spec.Object]:
    return jobs.history(job_id)


@router.get("/jobs/{job_id}/report", summary="读取指定修订，默认当前版")
def report(jobs: Jobs, job_id: JobId, revision: Positive | None = None) -> spec.Object:
    return jobs.report(job_id, revision)


@router.post(
    "/jobs/{job_id}/analysis-report",
    summary="预览本地摘要或单次授权生成未核验的分析草稿，不写入正式报告",
)
def analysis_report(jobs: Jobs, job_id: JobId, body: spec.AnalysisRequest) -> spec.AnalysisReport:
    return spec.AnalysisReport.model_validate(jobs.analysis_report(job_id, **body.model_dump()))


@router.post(
    "/jobs/{job_id}/revisions/preview", summary="按当前报告和签认序号预览完整重算，不写入版本"
)
def preview_revision(jobs: Jobs, job_id: JobId, body: spec.Preview) -> spec.DraftResult:
    return spec.DraftResult.model_validate(
        jobs.preview(job_id, **body.model_dump(exclude_none=True))
    )


@router.post(
    "/jobs/{job_id}/revisions", summary="重算并写入新修订，未传项沿用。可绑定预览摘要和签认序号"
)
def revise(jobs: Jobs, job_id: JobId, body: spec.Revision) -> spec.Item:
    return spec.Item.model_validate(jobs.revise(job_id, **body.model_dump(exclude_none=True)))


@router.post("/jobs/{job_id}/exports", summary="出具当前版本的离线核验包。外部汇总排序需单次批准")
def release(jobs: Jobs, job_id: JobId, body: spec.Release) -> spec.Object:
    return jobs.release(
        job_id,
        expected_revision=body.expected_revision,
        expected_seq=body.expected_seq,
        approve_assist=body.approve_assist,
        assist_fn=assist_report,
    )


@router.get(
    "/jobs/{job_id}/exports/{archive}",
    summary="下载已登记且摘要一致的核验包",
    responses={200: _BYTES},
    response_class=FileResponse,
)
def archive_file(
    jobs: Jobs,
    job_id: JobId,
    archive: Annotated[str, Path(pattern=r"^r[1-9][0-9]{0,18}-[a-f0-9]{16}\.zip$")],
) -> FileResponse:
    return FileResponse(
        jobs.archive(job_id, archive), media_type="application/zip", filename=archive
    )


@router.get("/jobs/{job_id}/acceptance", summary="核对条款、争议、版本和双方意见")
def acceptance(jobs: Jobs, job_id: JobId) -> spec.Object:
    return jobs.acceptance.get(job_id)


@router.post("/jobs/{job_id}/terms", summary="记录出具人约定或未署名合同草稿")
def terms(
    jobs: Jobs, job_id: JobId, request: Request, body: spec.Agreement, credential: Token = None
) -> spec.Object:
    return jobs.acceptance.save_terms(
        job_id, credential=_identity(request, credential), **body.model_dump()
    )


@router.post("/jobs/{job_id}/disputes", summary="合同一方提出争议")
def dispute(
    jobs: Jobs, job_id: JobId, request: Request, body: spec.Dispute, credential: Token = None
) -> spec.Object:
    return jobs.acceptance.dispute(
        job_id, credential=_identity(request, credential), **body.model_dump()
    )


@router.post("/jobs/{job_id}/resolve", summary="出具人说明处置依据")
def resolve(
    jobs: Jobs, job_id: JobId, request: Request, body: spec.Resolution, credential: Token = None
) -> spec.Object:
    return jobs.acceptance.resolve(
        job_id, credential=_identity(request, credential), **body.model_dump()
    )


@router.post("/jobs/{job_id}/publish", summary="出具人发布可供双方核验的快照")
def publish(
    jobs: Jobs, job_id: JobId, request: Request, body: spec.Stamp, credential: Token = None
) -> spec.Object:
    return jobs.acceptance.publish(
        job_id, credential=_identity(request, credential), **body.model_dump()
    )


@router.post("/jobs/{job_id}/decisions", summary="当前合同一方确认或退回指定摘要对应的版本")
def decide(
    jobs: Jobs, job_id: JobId, request: Request, body: spec.Decision, credential: Token = None
) -> spec.Object:
    return jobs.acceptance.decide(
        job_id, credential=_identity(request, credential), **body.model_dump()
    )


@router.get("/jobs/{job_id}/publication", summary="获取可独立核对的发布快照")
def publication(jobs: Jobs, job_id: JobId, version: Positive | None = None) -> spec.Object:
    return jobs.acceptance.export(job_id, version=version)


@router.post("/verify", summary="与本机原库核对已有快照和意见是否仍为当前版本")
def verify_contract(jobs: Jobs, body: spec.Object) -> spec.Object:
    return jobs.acceptance.verify(body)


@router.post(
    "/jobs/{job_id}/inquiry", summary="只读查询当前任务，逐项引用版本和来源，不保存或外发问题"
)
def inquire(jobs: Jobs, job_id: JobId, body: spec.Inquiry) -> spec.Answer:
    return spec.Answer.model_validate(FootballInquiry(jobs).ask(job_id, **body.model_dump()))


@router.post("/trace", summary="按一项完整标识追溯本机发布记录和同版导出登记")
def trace_publication(jobs: Jobs, body: spec.Trace) -> spec.Publications:
    result = trace_acceptance(
        jobs.store,
        **{body.by: body.value},
        revision=body.revision,
        version=body.version,
        limit=body.limit,
    )
    return spec.Publications.model_validate(result)

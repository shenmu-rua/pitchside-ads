"""Versioned transport types for the local Rust client. Domain decisions stay in football."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Object = dict[str, Any]
Name = Annotated[str, Field(min_length=1, max_length=200)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
State = Literal["queued", "running", "cancelled", "failed", "finished"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Price(Input):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    price: str | int | float
    reference_ms: int = Field(30000, gt=0)
    currency: str = "CNY"
    source: str = ""
    scenario: bool = True


class Policy(Input):
    version: str | None = None
    min_score: float | None = None
    min_area_ratio: float | None = None
    min_clarity: float | None = None
    min_duration_ms: int | None = None
    full_area_ratio: float | None = None
    position_floor: float | None = None
    clutter_penalty: float | None = None


class Selection(Input):
    board: Name
    logo: Name | None = None
    brand: Name | None = None
    device: str = Field("cpu", pattern=r"^(cpu|0|[1-9][0-9]{0,3})$")
    title: Name | None = None
    match_id: Name | None = None
    match_name: Name | None = None
    sample_fps: float = Field(2.0, gt=0, le=30)
    max_duration_ms: int | None = Field(None, gt=0, le=10800000)
    rules: Policy | None = None
    rates: list[Price] | None = Field(None, max_length=256)


class Stream(Selection):
    stream_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")


class Change(Input):
    candidate_id: Name
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    brand_id: Name | None
    exclude: bool = False
    asset_id: Name | None = None
    operator: Name | None = None
    reason: str | None = Field(None, max_length=512)


class Draft(Input):
    expected_revision: int = Field(ge=1)
    operator: Name
    reason: str = Field(min_length=1, max_length=512)
    reviews: list[Change] | None = Field(None, max_length=2000)
    rules: Policy | None = None
    rates: list[Price] | None = Field(None, max_length=256)


class Preview(Draft):
    expected_seq: int = Field(ge=0)


class Revision(Draft):
    expected_seq: int | None = Field(None, ge=0)
    preview_sha256: Digest | None = None


class DraftResult(BaseModel):
    job_id: str
    expected_revision: int
    expected_seq: int
    operator: str
    reason: str
    preview_sha256: Digest
    summary: Object
    report: Object


class Party(Input):
    id: Name
    name: Name


class Terms(Input):
    contract_id: Name
    video_id: Name
    brand_id: Name
    party_a: Party
    party_b: Party
    metric: Literal["effective_seconds", "equivalent_seconds"]
    condition: Literal["gte", "gt"]
    minimum_seconds: str = Field(pattern=r"^[0-9]+(?:\.[0-9]+)?$", max_length=64)


class Stamp(Input):
    expected_revision: int = Field(ge=0)
    expected_seq: int = Field(ge=0)
    actor: str = Field("", max_length=256)


class Agreement(Stamp):
    terms: Terms


class Dispute(Stamp):
    reason: str = Field(min_length=1, max_length=512)
    candidate_id: Name | None = None


class Resolution(Stamp):
    dispute_id: int = Field(ge=1)
    resolution: Literal["corrected", "dismissed"]
    reason: str = Field(min_length=1, max_length=512)


class Decision(Stamp):
    version: int = Field(ge=1)
    sha256: Digest
    decision: Literal["confirm", "return"]
    reason: str = Field("", max_length=512)


class Release(Input):
    expected_revision: int = Field(ge=1)
    expected_seq: int = Field(ge=0)
    approve_assist: bool = False


class LlmSettingsInput(Input):
    url: str = Field(min_length=1, max_length=2048)
    model: str = Field(min_length=1, max_length=128)
    key: str | None = Field(default=None, min_length=16, max_length=512, repr=False)


class LlmSettings(BaseModel):
    url: str
    model: str
    has_key: bool
    source: Literal["saved", "environment", "none"]


class LlmTestResult(BaseModel):
    ok: bool
    message: str


class AnalysisRequest(Input):
    edit: str = Field(default="", max_length=600)
    previous: str = Field(default="", max_length=4096)
    expected_revision: int = Field(ge=1, le=2**63 - 1)
    expected_seq: int = Field(ge=0, le=2**63 - 1)
    approve_llm: bool = False
    approval_token: Digest | None = None


class AnalysisFacts(Input):
    observed_ms: int
    board_visible_ms: int
    known_ms: int
    unknown_ms: int
    brand_count: int


class AnalysisReport(BaseModel):
    revision: int
    seq: int
    mode: Literal["local", "llm"]
    reason: Literal["disabled", "not_approved", "unavailable", "invalid", "error", "ok"]
    ready: bool
    provider_host: str | None
    model: str | None
    approval_token: Digest | None
    facts: AnalysisFacts
    text: str


class Task(BaseModel):
    id: str
    video_id: str
    title: str
    source_kind: str
    match_id: str
    match_name: str
    status: State
    revision: int
    processed_frames: int
    processed_ms: int
    progress_ratio: float | None
    error: str | None
    summary: Object
    created_at: str
    updated_at: str


class Tasks(BaseModel):
    total: int
    items: list[Task]


class Item(Task):
    segment_values: Object = Field(default_factory=dict)
    config: Object
    exports: list[Object]
    export_status: Literal["preparing", "ready", "failed", "none"]
    audit: list[Object]
    report: Object | None


class Samples(BaseModel):
    total: int
    items: list[Object]


class Catalog(BaseModel):
    board: list[Object]
    logo: list[Object]
    brand: list[Object]
    streams: list[str]
    limits: Object
    role: Literal["read", "operate", "admin"]
    services: dict[str, bool]
    acceptance_ready: bool
    recovered: int


class Inquiry(Input):
    question: str = Field(min_length=1, max_length=120)
    expected_revision: int | None = Field(None, ge=0, le=2**63 - 1)
    expected_seq: int | None = Field(None, ge=0, le=2**63 - 1)


class Citation(BaseModel):
    field: str
    excerpt: str
    revision: int
    seq: int


class Answer(BaseModel):
    job_id: str
    revision: int | None
    seq: int | None
    intent: str
    answered: bool
    answer: str
    sources: list[Citation]
    limitations: list[str]


class Trace(Input):
    by: Literal["contract_id", "job_id", "video_id", "sha256", "reference"]
    value: str = Field(min_length=1, max_length=256)
    revision: int | None = Field(None, ge=1, le=2**63 - 1)
    version: int | None = Field(None, ge=1, le=2**63 - 1)
    limit: int = Field(10, ge=1, le=50)


class ExportReference(BaseModel):
    revision: int
    acceptance_version: int
    acceptance_seq: int
    acceptance_status: str
    archive_sha256: Digest
    manifest_sha256: Digest
    current: bool


class TraceResult(BaseModel):
    job_id: str
    video_id: str
    contract_id: str
    revision: int
    version: int
    sha256: Digest
    reference: str
    current: bool
    status: str
    current_status: str
    decision_state: str
    party_a: Literal["pending", "confirm", "return"]
    party_b: Literal["pending", "confirm", "return"]
    package: ExportReference | None


class Publications(BaseModel):
    items: list[TraceResult]
    truncated: bool

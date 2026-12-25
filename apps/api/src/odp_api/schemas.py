"""接口的请求与响应格式（D9-web 第 7 节）。

这里的每个类都会出现在 FastAPI 自动生成的接口文档里，前端的 TypeScript 类型由接口文档生成（FR-W11）：
改了这里的字段名，前端重新生成类型之后，用到旧字段的地方在类型检查时报错。所以字段名一旦定下，改动要和前端一起提交。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    """所有出错响应的格式（IF-APP-03）：说明发生了什么，提示怎么改。"""

    message: str = Field(description="发生了什么，一句话")
    hint: str | None = Field(default=None, description="怎么改；确实没有时为空")


class CurrentModel(BaseModel):
    """当前模型：所有检测都用它。"""

    ref: str = Field(description="模型的身份：训练运行的引用")
    display_name: str
    backend: str = Field(description="预测器的名字，例如 demo、ultralytics、onnx")
    classes: list[str]
    display_names: dict[str, str] = Field(description="类别 → 显示名，与画在图上的一致")
    thresholds: dict[str, float] = Field(description="每类的推理阈值，来自模型说明")
    alarm_class: str = Field(description="告警类别：检测结果里有它就算违规")
    alarm_class_known: bool = Field(description="告警类别在不在这个模型的类别表里")


class Limits(BaseModel):
    """上传的上限：前端据此提前提示，数字只在后端写一处。"""

    max_image_bytes: int
    max_batch_images: int
    max_batch_bytes: int


class Health(BaseModel):
    """健康检查。"""

    status: str = Field(description="ok")
    version: str = Field(description="Web 后端 odp-api 的版本")
    core_version: str = Field(description="核心库 odplatform 的版本")
    current_model: CurrentModel | None = Field(description="还没有可用的模型时为空")
    limits: Limits


class BackendInfo(BaseModel):
    """一个后端：能不能用，不能用的原因。"""

    name: str
    available: bool
    reason: str | None = None


class ModelInfo(BaseModel):
    """模型列表里的一项：只读模型说明，不加载权重。"""

    ref: str
    display_name: str
    aliases: list[str]
    dataset: str = Field(description="数据集版本，例如 helmet@3f9a1c2b7e4d")
    created_at: str
    metrics: dict[str, float] = Field(description="训练时的指标摘要，例如 mAP50")
    classes: list[str]
    display_names: dict[str, str]
    thresholds: dict[str, float]
    thresholds_ready: bool = Field(description="每个类别都有推理阈值")
    predictor: str
    backends: list[BackendInfo]
    selectable: bool = Field(description="能不能选为当前模型")
    reason: str | None = Field(default=None, description="不能选的原因和办法")
    is_current: bool
    current_backend: str | None = Field(default=None, description="是当前模型时，正在用的后端")


class SwitchModel(BaseModel):
    """切换当前模型。"""

    ref: str = Field(description="模型的引用、别名或显示名")
    backend: str | None = Field(default=None, description="不写时用模型说明里的预测器")


class DetectionBox(BaseModel):
    """一个检测框。"""

    cls: str = Field(description="类别名，例如 head")
    display_name: str = Field(description="显示名，例如 未戴安全帽（与画在图上的一致）")
    score: float = Field(description="置信度，0～1")
    box: tuple[float, float, float, float] = Field(
        description="(x1, y1, x2, y2)，绝对像素，显示方向"
    )


class RecordModel(BaseModel):
    """检测当时用的模型（FR-W7）：之后切换模型，这里不变。"""

    ref: str
    display_name: str
    backend: str


class Record(BaseModel):
    """一条历史记录：一张图的一次检测。单图检测的响应、历史详情都是它。"""

    id: str
    created_at: str = Field(description="检测时间，本地时间，ISO 8601，带时区")
    filename: str = Field(description="上传时的文件名，只用于显示")
    batch_id: str | None = Field(description="属于哪个批量任务；单图检测为空")
    model: RecordModel
    thresholds: dict[str, float] = Field(description="检测当时每类的推理阈值")
    alarm_class: str = Field(description="检测当时的告警类别")
    detections: list[DetectionBox]
    display_names: dict[str, str] = Field(description="检测当时每个类别的显示名，与画在图上的一致")
    violation: bool = Field(description="检测结果里有告警类别的框")
    width: int
    height: int
    image_url: str = Field(description="原图")
    rendered_url: str = Field(description="画好框的图")


class BatchCreated(BaseModel):
    """批量任务已经收下，在后台排队。"""

    id: str
    total: int = Field(description="要检测的图片张数")
    skipped: int = Field(description="zip 里被跳过的非图片文件个数")


class BatchItem(BaseModel):
    """批量任务里的一张图。"""

    index: int
    filename: str
    status: Literal["pending", "done", "failed"]
    record_id: str | None = Field(default=None, description="检测成功时的历史记录编号")
    violation: bool | None = None
    error: str | None = Field(default=None, description="失败的原因")


class BatchStatus(BaseModel):
    """批量任务的进度和结果。"""

    id: str
    created_at: str
    total: int
    done: int = Field(description="已处理的张数（含失败）；进度 = done / total")
    failed: int
    status: Literal["queued", "running", "finished", "failed"] = Field(
        description="finished：全部处理完（个别图片可能失败）；failed：任务中断（例如后端重启），可以重新提交"
    )
    items: list[BatchItem]


class RecordPage(BaseModel):
    """一页历史记录，新的在前。"""

    total: int = Field(description="符合条件的记录总数")
    page: int
    size: int
    items: list[Record]


class RecordedModel(BaseModel):
    """历史里出现过的一个模型：模型后来删了，也能按它筛选。"""

    ref: str
    display_name: str
    records: int


class StatPoint(BaseModel):
    """统计里的一天（或一周）。"""

    period: str = Field(description="按天时是日期；按周时是那一周的星期一")
    images: int = Field(description="检测张数")
    violations: int = Field(description="违规张数")
    rate: float | None = Field(description="违规率，0～1；这一段没有检测时为空")

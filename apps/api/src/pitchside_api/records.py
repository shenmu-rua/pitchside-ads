"""单图检测与历史记录（FR-W4、FR-W7）：存原图 → 检测 → 存画好的图 → 写一条历史记录。

单图接口和批量任务都调用这里的 detect_and_record：两条路走的是同一段代码、同一个检测器。
历史记录把检测当时的模型引用、显示名、后端、每类阈值和告警类别都存下来：之后切换模型、改告警类别，
旧记录的判定不变。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from pitchside_api.db import api_dir
from pitchside_api.schemas import DetectionBox, Record, RecordModel
from pitchside_api.state import AppState
from pitchside_api.storage import check_image, display_name, new_id, save_original, save_rendered

logger = logging.getLogger(__name__)
IMAGE_URL = "/api/v1/images/{id}/{kind}"


def now() -> datetime:
    """现在的本地时间（带时区）。测试里替换它来造不同日子的记录。"""
    return datetime.now().astimezone()


def detect_and_record(
    state: AppState,
    data: bytes,
    filename: str | None,
    *,
    batch_id: str | None = None,
    item: int | None = None,
) -> Record:
    """检测一张上传的图，写一条历史记录。

    Raises:
        ApiError: 图片不合格（413、415），或者还没有可用的模型（503）。
        PitchsideError: 核心库报出的问题。

    Args:
        batch_id、item: 属于批量任务时，任务编号和这张图在任务里的序号。
    """
    image = check_image(data)
    at = now()
    record_id, day = new_id(), at.date().isoformat()
    original = save_original(record_id, day, image)
    outcome = state.detector.detect(api_dir() / original)
    rendered = save_rendered(record_id, day, outcome.rendered)
    model, alarm = outcome.model, state.alarm_class
    row = {
        "id": record_id,
        "created_at": at.isoformat(timespec="seconds"),
        "batch_id": batch_id,
        "filename": display_name(filename, keep_dirs=batch_id is not None),
        "original_path": original,
        "rendered_path": rendered,
        "model_ref": model.ref,
        "model_name": model.display_name,
        "backend": model.backend,
        "thresholds": dict(model.thresholds),
        "alarm_class": alarm,
        "detections": [
            {**d.to_dict(), "display_name": model.names.get(d.cls, d.cls)}
            for d in outcome.detections
        ],
        "display_names": {c: model.names.get(c, c) for c in model.classes},
        "violation": any(d.cls == alarm for d in outcome.detections),
        "width": outcome.width,
        "height": outcome.height,
    }
    state.db.insert_record(row, item=item)
    logger.debug("记录 %s：%d 个框，违规 %s", record_id, len(row["detections"]), row["violation"])
    return to_record(row)


def to_record(row: dict[str, Any]) -> Record:
    """数据库里的一行 → 接口的响应。"""

    def loads(value: Any) -> Any:
        return json.loads(value) if isinstance(value, str) else value

    return Record(
        id=row["id"],
        created_at=row["created_at"],
        filename=row["filename"],
        batch_id=row["batch_id"],
        model=RecordModel(
            ref=row["model_ref"], display_name=row["model_name"], backend=row["backend"]
        ),
        thresholds=loads(row["thresholds"]),
        alarm_class=row["alarm_class"],
        detections=[DetectionBox(**d) for d in loads(row["detections"])],
        display_names=loads(row["display_names"]),
        violation=bool(row["violation"]),
        width=row["width"],
        height=row["height"],
        image_url=IMAGE_URL.format(id=row["id"], kind="original"),
        rendered_url=IMAGE_URL.format(id=row["id"], kind="rendered"),
    )

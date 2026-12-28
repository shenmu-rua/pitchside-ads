"""历史与统计（FR-W6、FR-W8、FR-W16）：筛选条件、按天或按周汇总、导出 CSV。

日期都按服务器的本地时间：记录的 created_at 是带时区的本地时间，前 10 个字符就是那一天。
统计把没有检测的日子也列出来（张数为 0、违规率为空），折线图上不会把两天直接连起来。
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

from pitchside_api.errors import ApiError
from pitchside_api.records import now
from pitchside_api.schemas import StatPoint

DEFAULT_DAYS = 30
MAX_DAYS = 731  # 统计最多两年：再长的话图上一天只剩一根线
MAX_EXPORT_ROWS = 100_000
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")  # 表格软件会把这些开头的单元格当成公式


@dataclass(frozen=True)
class Filters:
    """历史与统计共用的筛选条件；都可以不填。"""

    start: date | None = None
    end: date | None = None
    model: str | None = None
    violation: bool | None = None

    def where(self) -> tuple[str, list[Any]]:
        """SQL 的 WHERE 子句与参数。日期按字符串比较（ISO 格式按字典序就是按时间），能用上索引。"""
        if self.start and self.end and self.start > self.end:
            raise ApiError(400, "开始日期晚于结束日期", hint="交换一下两个日期")
        clauses, args = [], []
        if self.start:
            clauses.append("created_at >= ?")
            args.append(self.start.isoformat())
        if self.end:
            clauses.append("created_at < ?")
            args.append((self.end + timedelta(days=1)).isoformat())
        if self.model:
            clauses.append("model_ref = ?")
            args.append(self.model)
        if self.violation is not None:
            clauses.append("violation = ?")
            args.append(int(self.violation))
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", args


def stats_range(start: date | None, end: date | None) -> tuple[date, date]:
    """统计的时间范围：默认最近 30 天（含今天）。

    Raises:
        ApiError: 开始晚于结束，或者超过两年（400）。
    """
    end = end or now().date()
    start = start or end - timedelta(days=DEFAULT_DAYS - 1)
    if start > end:
        raise ApiError(400, "开始日期晚于结束日期", hint="交换一下两个日期")
    if (end - start).days + 1 > MAX_DAYS:
        raise ApiError(
            400, f"时间范围超过 {MAX_DAYS} 天", hint="缩小时间范围，或者按周统计一段一段看"
        )
    return start, end


def summarize(
    daily: dict[str, tuple[int, int]], start: date, end: date, by: Literal["day", "week"]
) -> list[StatPoint]:
    """按天的（张数，违规张数）→ 每天或每周一个点；没有检测的日子也列出来。"""
    buckets: dict[str, list[int]] = {}
    day = start
    while day <= end:
        key = day if by == "day" else day - timedelta(days=day.weekday())  # 那一周的星期一
        images, violations = daily.get(day.isoformat(), (0, 0))
        bucket = buckets.setdefault(key.isoformat(), [0, 0])
        bucket[0] += images
        bucket[1] += violations
        day += timedelta(days=1)
    return [
        StatPoint(
            period=period,
            images=images,
            violations=violations,
            rate=round(violations / images, 4) if images else None,
        )
        for period, (images, violations) in buckets.items()
    ]


def _cell(value: Any) -> Any:
    """防止表格软件把文件名之类当公式执行（CSV 注入）：以 = + - @ 开头的文字前面加一个单引号。"""
    return "'" + value if isinstance(value, str) and value.startswith(FORMULA_START) else value


def to_csv(header: list[str], rows: list[list[Any]]) -> str:
    """CSV 文字：带 BOM，Excel 直接打开中文不乱码（和核心库写 CSV 的约定一样）。"""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(header)
    writer.writerows([[_cell(v) for v in row] for row in rows])
    return "\ufeff" + buffer.getvalue()


RECORD_HEADER = [
    "时间",
    "文件名",
    "违规",
    "告警类别",
    "检测结果",
    "模型",
    "模型引用",
    "后端",
    "阈值",
    "批量任务",
    "记录编号",
]


def record_row(row: dict[str, Any]) -> list[Any]:
    """一条历史记录在 CSV 里的一行。"""
    detections = json.loads(row["detections"])
    found = "；".join(f"{d['display_name']} {d['score']:.2f}" for d in detections)
    thresholds = "；".join(f"{k} {v}" for k, v in json.loads(row["thresholds"]).items())
    return [
        row["created_at"], row["filename"], "是" if row["violation"] else "否", row["alarm_class"],
        found, row["model_name"], row["model_ref"], row["backend"], thresholds, row["batch_id"] or "", row["id"],
    ]  # fmt: skip

"""本机任务通知和按播出日手动生成的质检日报。无后台线程、网络及定时器。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

from pitchside_api.football_store import StoreError, StoreNotFound, _json, _now, _safe

if TYPE_CHECKING:
    from pitchside_api.football_jobs import FootballJobs


# 使用可选扩展，不改变 FootballStore 的库版本。旧库在第一次访问时原子安装。
_DDL = {
    "operations_schema": """CREATE TABLE operations_schema (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL)""",
    "operations_reads": """CREATE TABLE operations_reads (
        audit_seq INTEGER PRIMARY KEY REFERENCES audit(seq), read_at TEXT NOT NULL)""",
    "operations_delivery": """CREATE TABLE operations_delivery (
        audit_seq INTEGER NOT NULL REFERENCES audit(seq), channel TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('sending','sent','retry')),
        attempts INTEGER NOT NULL CHECK(attempts>0), updated_at TEXT NOT NULL,
        PRIMARY KEY(audit_seq,channel))""",
    "operations_dates": """CREATE TABLE operations_dates (
        seq INTEGER PRIMARY KEY, video_id TEXT NOT NULL REFERENCES broadcasts(id),
        day TEXT NOT NULL, operator TEXT NOT NULL, at TEXT NOT NULL)""",
    "operations_dates_video": "CREATE INDEX operations_dates_video ON operations_dates(video_id,seq DESC)",
    "operations_dates_day": "CREATE INDEX operations_dates_day ON operations_dates(day,video_id)",
    "operations_daily": """CREATE TABLE operations_daily (
        day TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
        fingerprint TEXT NOT NULL, generated_at TEXT NOT NULL, operator TEXT NOT NULL,
        payload TEXT NOT NULL, sha256 TEXT NOT NULL,
        PRIMARY KEY(day,version), UNIQUE(day,fingerprint))""",
}
for _table, _key in (
    ("operations_reads", "audit_seq=NEW.audit_seq"),
    ("operations_dates", "seq=NEW.seq"),
    ("operations_daily", "day=NEW.day AND (version=NEW.version OR fingerprint=NEW.fingerprint)"),
):
    # REPLACE 的隐式删除在 SQLite 默认设置下不会执行删除触发器。
    for _action in ("UPDATE", "DELETE", "INSERT"):
        _name = f"{_table}_guard_{_action.lower()}"
        _when = f"WHEN EXISTS(SELECT 1 FROM {_table} WHERE {_key}) " if _action == "INSERT" else ""
        _DDL[_name] = (
            f"CREATE TRIGGER {_name} BEFORE {_action} ON {_table} "
            f"{_when}BEGIN SELECT RAISE(ABORT,'append only'); END"
        )


def _schema(c, *, initialize=False):
    found = dict(c.execute("SELECT name,sql FROM sqlite_master WHERE name GLOB 'operations_*'"))
    if not found and initialize:
        for sql in _DDL.values():
            c.execute(sql)
        c.execute("INSERT INTO operations_schema VALUES(1,1)")
        return
    if found != _DDL or [tuple(row) for row in c.execute("SELECT * FROM operations_schema")] != [
        (1, 1)
    ]:
        raise StoreError("通知与日报库版本不兼容或保护结构不完整")


def _day(value) -> date:
    try:
        parsed = date.fromisoformat(value)
        if type(value) is str and parsed.isoformat() == value:
            return parsed
    except (TypeError, ValueError):
        pass
    raise StoreError("播出日期应为 YYYY-MM-DD 格式的有效日期")


def _operator(value):
    if (
        type(value) is not str
        or value.strip() != value
        or not re.fullmatch(r"[^\W_][\w .·-]{0,63}", value)
    ):
        raise StoreError("登记人须使用姓名或工号，最长 64 个字符")
    return _safe(value)


def _identifier(value):
    if type(value) is not str or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", value):
        raise StoreError("任务编号或播出编号无效")
    return value


def _number(value, *, minimum=1, maximum=2**63 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise StoreError("编号、版本或分页参数超出允许范围")
    return value


def _channel(value):
    if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", value):
        raise StoreError("通知渠道只允许使用已配置的本地代号")
    return value


def _time(value):
    try:
        moment = datetime.fromisoformat(value)
        if moment.utcoffset() == timedelta(0):
            return moment
    except (TypeError, ValueError):
        pass
    raise StoreError("通知或日报记录时间无效")


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _stats(raw):
    try:
        row = json.loads(raw)
        if type(row) is dict and type(row.get("media", {})) is dict:
            return row
    except (TypeError, ValueError, RecursionError):
        pass
    raise StoreError("任务摘要无效或超过质检读取上限")


def _metric(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def _disconnects(kind, summary):
    if kind not in ("stream", "camera"):
        return 0
    media = summary.get("media", {})
    n = _metric(media.get("disconnects"))
    if media.get("stop_reason") == "disconnected":
        return max(1, n or 0)
    return n


_MESSAGES = {
    "finished": "分析完成，结果可供核验",
    "disconnected": "直播曾中断，已保存可核验的片段",
    "cancelled": "分析已取消",
    "failed": "分析未完成，请检查来源、配置与本机空间",
    "recovered": "服务重启，未完成任务已中止",
    "export_failed": "分析结果已保存，报告导出未完成，可手动重试",
}
_EVENTS = "('finished','failed','cancelled','recovered','export_failed')"
_NOTICE_FROM = f""" FROM audit a LEFT JOIN operations_reads r ON r.audit_seq=a.seq
    WHERE a.action IN {_EVENTS}"""
_NOTICE_SELECT = (
    """SELECT a.seq,a.job_id,a.at,a.action,a.revision,r.read_at,j.processed_frames,
    j.processed_ms,b.source_kind,
    CASE WHEN length(j.summary)<=1048576 THEN j.summary END,
    (SELECT at FROM audit WHERE job_id=a.job_id AND action='running' ORDER BY seq LIMIT 1)
    FROM audit a JOIN jobs j ON j.id=a.job_id JOIN broadcasts b ON j.video_id=b.id
    LEFT JOIN operations_reads r ON r.audit_seq=a.seq
    WHERE a.action IN """
    + _EVENTS
)


def _notice(record):
    if record is None:
        raise StoreNotFound("找不到这条任务通知")
    seq, job, at, action, revision, read, frames, processed, source, raw, started = record
    if read is not None:
        _time(read)
    elapsed = None
    end = _time(at)
    if started and action != "export_failed":
        delta = end - _time(started)
        if delta >= timedelta(0):
            elapsed = delta // timedelta(milliseconds=1)
    n = _disconnects(source, _stats(raw)) if action == "finished" else None
    kind = "disconnected" if n else action
    return {
        "id": seq,
        "job_id": _identifier(job),
        "kind": kind,
        "action": action,
        "at": at,
        "message": _MESSAGES[kind],
        "read_at": read,
        "unread": read is None,
        "revision": revision,
        "duration_ms": elapsed,
        "processed_frames": frames,
        "processed_ms": processed,
        "disconnects": n,
    }


def _get_notice(c, seq):
    return _notice(c.execute(_NOTICE_SELECT + " AND a.seq=?", (_number(seq),)).fetchone())


def _broadcast(c, job):
    row = c.execute(
        """SELECT j.video_id,d.day,d.operator,d.at FROM jobs j
      LEFT JOIN operations_dates d ON d.seq=(
        SELECT max(seq) FROM operations_dates WHERE video_id=j.video_id
      ) WHERE j.id=?""",
        (_identifier(job),),
    ).fetchone()
    if row is None:
        raise StoreNotFound("找不到足球分析任务")
    if row[1] is not None:
        _day(row[1])
        _operator(row[2])
        _time(row[3])
    return {
        "job_id": job,
        "video_id": _identifier(row[0]),
        "day": row[1],
        "operator": row[2],
        "updated_at": row[3],
    }


_DAY_SELECT = """SELECT j.id,j.video_id,b.match_id,j.status,j.revision,b.source_kind,
    CASE WHEN j.status='finished' AND length(j.summary)<=1048576 THEN j.summary END,
    CASE WHEN j.revision IS NULL THEN 'none'
        WHEN EXISTS (SELECT 1 FROM audit a WHERE a.job_id=j.id AND a.revision=j.revision
          AND a.action='exported') THEN 'ready'
        WHEN EXISTS (SELECT 1 FROM audit a WHERE a.job_id=j.id AND a.revision=j.revision
          AND a.action='export_failed') THEN 'failed'
        ELSE 'preparing' END
    FROM operations_dates d JOIN broadcasts b ON b.id=d.video_id
    JOIN jobs j ON j.video_id=d.video_id WHERE d.day=?
    AND d.seq=(SELECT max(seq) FROM operations_dates WHERE video_id=d.video_id)
    ORDER BY j.id LIMIT 1001"""

_COUNTS = ("observed_ms", "board_visible_ms", "unknown_ms", "gap_ms", "missing_evidence_frames")
_CHECKS = ("calibrated", "coverage_complete", "evidence_complete")


def _entry(row, match_number):
    job, video, _, status, revision, source, raw, export = row
    sample = _stats(raw) if status == "finished" else {}
    # 质检按任务列示，重复分析与多路播出不能相加成一场比赛的曝光。
    timed = status == "finished" and source != "image"
    item = {
        "job_id": _identifier(job),
        "video_id": _identifier(video),
        "match_number": match_number,
        "source_kind": source,
        "status": status,
        "revision": revision,
        "export_status": export,
        "disconnects": _disconnects(source, sample) if timed else None,
        **{k: _metric(sample.get(k)) if timed else None for k in _COUNTS},
        **{k: sample[k] if timed and type(sample.get(k)) is bool else None for k in _CHECKS},
    }
    return {**item, "flags": _flags(item)}


def _flags(item):
    status, export = item["status"], item["export_status"]
    timed = status == "finished" and item["source_kind"] != "image"
    flags = []
    if status == "failed":
        flags.append("analysis_failed")
    if export == "failed":
        flags.append("export_failed")
    if timed:
        flags.extend(
            k for k in ("disconnects", "gap_ms", "missing_evidence_frames", "unknown_ms") if item[k]
        )
        flags.extend("no_" + k for k in _CHECKS if item[k] is False)
        if any(item[k] is None for k in (*_CHECKS, *_COUNTS, "disconnects")):
            flags.append("incomplete_metrics")
    return flags


def _check_items(items):
    """快照只容纳已知质检字段。恢复和读取历史时，连同摘要一起验证。"""
    expected = {
        "job_id",
        "video_id",
        "match_number",
        "source_kind",
        "status",
        "revision",
        "export_status",
        "disconnects",
        *_COUNTS,
        *_CHECKS,
        "flags",
    }
    previous = ""
    for item in items:
        if type(item) is not dict or set(item) != expected:
            raise ValueError
        job = _identifier(item["job_id"])
        _identifier(item["video_id"])
        _number(item["match_number"], maximum=len(items))
        finished = item["status"] == "finished"
        timed = finished and item["source_kind"] != "image"
        if (
            job <= previous
            or item["status"] not in ("queued", "running", "finished", "failed", "cancelled")
            or item["source_kind"] not in ("image", "file", "video", "stream", "camera")
            or item["export_status"]
            not in (("ready", "failed", "preparing") if finished else ("none",))
            or (item["revision"] is not None) != finished
            or item["flags"] != _flags(item)
        ):
            raise ValueError
        if finished:
            _number(item["revision"])
        for key in (*_COUNTS, "disconnects", *_CHECKS):
            value = item[key]
            if value is not None and (
                not timed or (type(value) is not bool if key in _CHECKS else _metric(value) is None)
            ):
                raise ValueError
        previous = job


def _summary(items):
    return {
        "jobs": len(items),
        "matches": len({r["match_number"] for r in items}),
        "broadcasts": len({r["video_id"] for r in items}),
        **{
            s: sum(r["status"] == s for r in items)
            for s in ("queued", "running", "finished", "failed", "cancelled")
        },
        "image_jobs": sum(r["source_kind"] == "image" for r in items),
        "flagged_jobs": sum(bool(r["flags"]) for r in items),
        "disconnected_jobs": sum(bool(r["disconnects"]) for r in items),
        "export_failed_jobs": sum(r["export_status"] == "failed" for r in items),
        "incomplete_coverage_jobs": sum(r["coverage_complete"] is False for r in items),
        "missing_evidence_jobs": sum(
            r["evidence_complete"] is False or bool(r["missing_evidence_frames"]) for r in items
        ),
        "uncalibrated_jobs": sum(r["calibrated"] is False for r in items),
        "incomplete_metrics_jobs": sum("incomplete_metrics" in r["flags"] for r in items),
    }


def _snapshot(c, day):
    items = []
    matches = {}
    for row in c.execute(_DAY_SELECT, (day,)):
        if len(items) >= 1000:
            raise StoreError("单日登记任务超过 1000 条，请先缩小质检范围")
        match_number = matches.setdefault(row[2], len(matches) + 1)
        items.append(_entry(row, match_number))
    return {"summary": _summary(items), "items": items}


def _fingerprint(day, data):
    return _sha(["football_qc_v1", day, data])


def _unpack(record):
    if record is None:
        raise StoreNotFound("找不到对应的质检日报版本")
    day, version, fingerprint, generated_at, operator, payload, sha = record
    _day(day)
    _number(version)
    _time(generated_at)
    _operator(operator)
    if _sha(list(record)[:6]) != sha:
        raise StoreError("质检日报摘要与登记版本不符")
    try:
        data = json.loads(payload)
        if (
            type(data) is not dict
            or set(data) != {"summary", "items"}
            or type(data["items"]) is not list
            or len(data["items"]) > 1000
            or _fingerprint(day, data) != fingerprint
        ):
            raise ValueError
        _check_items(data["items"])
        if _json(_summary(data["items"])) != _json(data["summary"]):
            raise ValueError
    except (ValueError, TypeError, KeyError, RecursionError):
        raise StoreError("质检日报内容校验未通过") from None
    return {
        "day": day,
        "version": version,
        "fingerprint": fingerprint,
        "generated_at": generated_at,
        "operator": operator,
        "created": False,
        **data,
    }


def _daily(c, day, operator):
    data = _snapshot(c, day)
    fingerprint = _fingerprint(day, data)
    row = c.execute(
        "SELECT * FROM operations_daily WHERE day=? AND fingerprint=?", (day, fingerprint)
    ).fetchone()
    if row is not None:
        return _unpack(row)
    version = c.execute(
        "SELECT coalesce(max(version),0)+1 FROM operations_daily WHERE day=?", (day,)
    ).fetchone()[0]
    values = [day, version, fingerprint, _now(), operator, _json(data)]
    row = (*values, _sha(values))
    c.execute("INSERT INTO operations_daily VALUES(?,?,?,?,?,?,?)", row)
    return {**_unpack(row), "created": True}


def _verify_records(c):
    """离线恢复额外核对登记日期、消息引用、日报摘要、历史任务和报告版本。"""
    for video, day, operator, at in c.execute(
        "SELECT video_id,day,operator,at FROM operations_dates"
    ):
        _identifier(video)
        _day(day)
        _operator(operator)
        _time(at)
    for (
        seq,
        at,
        channel,
    ) in c.execute("""SELECT audit_seq,read_at,NULL FROM operations_reads UNION ALL
        SELECT audit_seq,updated_at,channel FROM operations_delivery"""):
        _get_notice(c, seq)
        _time(at)
        if channel is not None:
            _channel(channel)
    previous = None
    for row in c.execute("SELECT * FROM operations_daily ORDER BY day,version"):
        entry = _unpack(row)
        day, version = entry["day"], entry["version"]
        if version != (previous[1] + 1 if previous and previous[0] == day else 1):
            raise StoreError("质检日报版本不连续")
        previous = day, version
        for item in entry["items"]:
            job = _identifier(item["job_id"])
            revision = item["revision"]
            if not c.execute(
                """SELECT 1 FROM jobs j JOIN operations_dates d ON d.video_id=j.video_id
                 WHERE j.id=? AND j.video_id=? AND d.day=? LIMIT 1""",
                (job, item["video_id"], day),
            ).fetchone():
                raise StoreError("质检日报关联的任务或播出日期无效")
            if (
                revision is not None
                and not c.execute(
                    "SELECT 1 FROM reports WHERE job_id=? AND revision=?", (job, _number(revision))
                ).fetchone()
            ):
                raise StoreError("质检日报关联的报告版本无效")


class FootballOperations:
    """一个 FootballJobs 实例共享一个服务。通知和日报出错不会介入分析任务。"""

    def __init__(self, jobs: FootballJobs):
        self._store = jobs.store
        self._ready = False

    @contextmanager
    def _transaction(self, *, write=False):
        if not self._ready:
            with self._store._transaction(write=True) as c:
                _schema(c, initialize=True)
            self._ready = True
        with self._store._transaction(write=write) as c:
            _schema(c)
            yield c

    def notices(self, *, limit: int = 50, offset: int = 0, unread_only: bool = False) -> dict:
        _number(limit, maximum=100)
        _number(offset, minimum=0)
        if type(unread_only) is not bool:
            raise StoreError("未读筛选应为布尔值")
        with self._transaction() as c:
            total, read = c.execute("SELECT count(*),count(r.audit_seq)" + _NOTICE_FROM).fetchone()
            unread = total - read
            where = " AND r.audit_seq IS NULL" if unread_only else ""
            cursor = c.execute(
                _NOTICE_SELECT + where + " ORDER BY a.seq DESC LIMIT ? OFFSET ?", (limit, offset)
            )
            return {
                "total": unread if unread_only else total,
                "unread": unread,
                "items": [_notice(r) for r in cursor],
            }

    def mark_read(self, notice_id: int) -> dict:
        with self._transaction(write=True) as c:
            notice = _get_notice(c, notice_id)
            if notice["unread"]:
                c.execute("INSERT INTO operations_reads VALUES(?,?)", (notice_id, _now()))
                return _get_notice(c, notice_id)
            return notice

    def delivery_status(self, notice_id: int, *, channel: str) -> dict | None:
        """读取一次已配置通道的状态，不会触发任何投递。"""
        _channel(channel)
        with self._transaction() as c:
            _get_notice(c, notice_id)
            row = c.execute(
                "SELECT * FROM operations_delivery WHERE audit_seq=? AND channel=?",
                (notice_id, channel),
            ).fetchone()
            if row is None:
                return None
            _time(row["updated_at"])
            return dict(row)

    def deliver(self, notice_id: int, *, channel: str, send: Callable[[dict], bool]) -> dict:
        """只供受信任的本机进程显式接入已授权的通道。没有默认通道或自动重试。"""
        _channel(channel)
        if not callable(send):
            raise StoreError("尚未配置通知通道")
        key = notice_id, channel
        query = "SELECT * FROM operations_delivery WHERE audit_seq=? AND channel=?"
        with self._transaction(write=True) as c:
            notice = _get_notice(c, notice_id)
            previous = c.execute(query, key).fetchone()
            if previous and (
                previous["state"] == "sent"
                or (
                    previous["state"] == "sending"
                    and datetime.now(UTC) - _time(previous["updated_at"]) < timedelta(minutes=5)
                )
            ):
                return dict(previous)
            attempt = previous["attempts"] + 1 if previous else 1
            c.execute(
                """INSERT INTO operations_delivery VALUES(?,?,'sending',?,?)
                ON CONFLICT(audit_seq,channel) DO UPDATE SET state='sending',
                attempts=excluded.attempts,updated_at=excluded.updated_at""",
                (*key, attempt, _now()),
            )
        # 不持锁调用受信任适配器，不转交标题、审核人、异常、源地址或通道凭据。
        outgoing = {k: v for k, v in notice.items() if k not in ("read_at", "unread")}
        outgoing["delivery_id"] = _sha([channel, notice_id, notice["job_id"], notice["at"]])
        try:
            success = send(outgoing) is True
        except Exception:
            success = False
        with self._transaction(write=True) as c:
            c.execute(
                """UPDATE operations_delivery SET state=?,updated_at=?
               WHERE audit_seq=? AND channel=? AND attempts=? AND state='sending'""",
                ("sent" if success else "retry", _now(), *key, attempt),
            )
            return dict(c.execute(query, key).fetchone())

    def broadcast_date(self, job_id: str) -> dict:
        with self._transaction() as c:
            return _broadcast(c, job_id)

    def set_broadcast_date(self, job_id: str, day: str, *, operator: str) -> dict:
        _day(day)
        _operator(operator)
        with self._transaction(write=True) as c:
            current = _broadcast(c, job_id)
            if current["day"] == day:
                return current
            c.execute(
                "INSERT INTO operations_dates(video_id,day,operator,at) VALUES(?,?,?,?)",
                (current["video_id"], day, operator, _now()),
            )
            return _broadcast(c, job_id)

    def daily(self, day: str, *, operator: str) -> dict:
        _day(day)
        _operator(operator)
        with self._transaction(write=True) as c:
            return _daily(c, day, operator)

    def backfill(self, start_day: str, end_day: str, *, operator: str) -> dict:
        """首尾都包含，最多 31 天。一次事务内补齐，包括没有登记播出的日期。"""
        start, end = _day(start_day), _day(end_day)
        _operator(operator)
        count = (end - start).days + 1
        if not 1 <= count <= 31:
            raise StoreError("请按日期先后补算，单次至多 31 天")
        with self._transaction(write=True) as c:
            items = []
            jobs = 0
            for delta in range(count):
                day = (start + timedelta(days=delta)).isoformat()
                entry = _daily(c, day, operator)
                jobs += entry["summary"]["jobs"]
                if jobs > 4000:
                    raise StoreError("本次补算涉及的任务过多，请缩短日期区间")
                items.append(entry)
            created = sum(r["created"] for r in items)
            return {"created": created, "reused": count - created, "items": items}

    def daily_history(self, day: str, *, limit: int = 50, offset: int = 0) -> dict:
        _day(day)
        _number(limit, maximum=100)
        _number(offset, minimum=0)
        with self._transaction() as c:
            active = _fingerprint(day, _snapshot(c, day))
            count = c.execute(
                "SELECT count(*) FROM operations_daily WHERE day=?", (day,)
            ).fetchone()[0]
            items = []
            for row in c.execute(
                "SELECT * FROM operations_daily WHERE day=? ORDER BY version DESC LIMIT ? OFFSET ?",
                (day, limit, offset),
            ):
                entry = _unpack(row)
                del entry["items"]
                items.append({**entry, "current": entry["fingerprint"] == active})
            return {"total": count, "items": items}

    def daily_version(self, day: str, version: int) -> dict:
        _day(day)
        _number(version)
        with self._transaction() as c:
            return _unpack(
                c.execute(
                    "SELECT * FROM operations_daily WHERE day=? AND version=?", (day, version)
                ).fetchone()
            )

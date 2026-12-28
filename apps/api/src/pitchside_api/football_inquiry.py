"""单个足球任务的本机只读问答。只匹配整句，只引用本次快照中可核对的字段。"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.football.exposure import Rules
from pitchside_api import football_acceptance as acceptance
from pitchside_api.football_inputs import regular
from pitchside_api.football_store import (
    SCHEMA_VERSION,
    FootballStore,
    StoreConflict,
    StoreError,
    StoreNotFound,
    _safe,
    _version,
)

if TYPE_CHECKING:
    from pitchside_api.football_jobs import FootballJobs


# 问题绝不作为 SQL、文件名、检索表达式或提示词执行。
_QUESTIONS = {
    "status": (
        "任务状态",
        "任务状态是什么",
        "任务进度",
        "任务进度如何",
        "任务完成了吗",
        "分析进度如何",
        "任务进展如何",
        "任务进行到哪一步了",
        "任务现在是什么状态",
        "任务完成了多少",
        "任务的状态是什么",
        "报告修订号是多少",
    ),
    "gaps": (
        "证据缺口",
        "证据缺口有哪些",
        "证据有哪些缺口",
        "有哪些证据缺口",
        "有没有证据缺口",
        "有哪些证据缺失",
        "本任务有哪些证据缺口",
        "任务有哪些证据缺口",
        "证据是否完整",
        "缺失了多少帧证据",
        "证据完整吗",
        "有没有缺图",
        "缺了多少帧图片",
        "播出覆盖完整吗",
        "有没有断流",
        "有哪些断档",
        "时间轴有缺口吗",
    ),
    "limitations": (
        "报告限制",
        "报告有哪些限制",
        "报告限制有哪些",
        "分析有哪些限制",
        "有哪些分析限制",
        "有哪些报告限制",
        "任务有哪些限制",
        "有什么限制",
        "有哪些限制",
    ),
    "exposure": (
        "曝光时长",
        "曝光时长是多少",
        "广告栏可见时长是多少",
        "有效观察时长是多少",
        "未识别品牌的时长是多少",
    ),
    "events": (
        "最近有哪些事件",
        "最近的事件",
        "任务有哪些事件",
        "任务事件",
        "最近发生了什么",
        "有哪些操作记录",
    ),
    "reviews": (
        "有哪些复核记录",
        "复核记录",
        "复核依据",
        "复核依据是什么",
        "标注依据",
        "标注依据是什么",
        "人工复核依据是什么",
        "标注依据有哪些",
        "复核依据有哪些",
        "有哪些标注依据",
    ),
    "rules": (
        "规则",
        "曝光规则",
        "曝光规则是什么",
        "曝光规则有哪些",
        "采用了哪些曝光规则",
        "报告使用的曝光规则是什么",
        "复核规则",
        "复核规则是什么",
        "规则是什么",
        "规则有哪些",
        "曝光阈值有哪些",
    ),
    "version": (
        "规则版本",
        "规则版本是什么",
        "规则版本是多少",
        "用的是哪个规则版本",
        "曝光规则版本是什么",
        "复核规则版本是什么",
        "报告使用哪个规则版本",
        "曝光规则的版本是什么",
    ),
    "min_score": (
        "最低分数是多少",
        "曝光最低分数是多少",
        "曝光分数阈值是多少",
        "品牌曝光分数阈值是多少",
    ),
    "min_area_ratio": ("最小面积占比是多少", "最低面积占比是多少", "面积阈值是多少"),
    "min_clarity": ("最低清晰度是多少", "清晰度阈值是多少"),
    "min_duration_ms": (
        "最短曝光时长是多少",
        "最短时长是多少",
        "最短曝光时间是多少",
        "最短有效曝光是多少毫秒",
        "最短曝光时长是多少毫秒",
        "最短曝光时长",
    ),
    "full_area_ratio": ("满分面积占比是多少",),
    "position_floor": ("位置权重下限是多少",),
    "clutter_penalty": ("干扰系数是多少",),
    "terms": (
        "合同条款",
        "合同条款是什么",
        "合同条款有哪些",
        "合同要求是什么",
        "合同要求曝光多少秒",
        "合同约定了多少秒",
        "合同最低时长是多少",
        "合同的曝光口径是什么",
        "合同考核哪个品牌",
        "合同规定的最低曝光时长是多少",
        "合同约定的曝光时长是多少",
        "合同最低曝光秒数是多少",
        "合同约定的品牌是什么",
        "合同门槛是多少",
        "验收门槛是多少",
    ),
    "assessment": (
        "合同达标了吗",
        "合同是否达标",
        "曝光达标了吗",
        "是否满足合同要求",
        "验收达标了吗",
        "合同达标情况如何",
    ),
    "acceptance": (
        "签认状态",
        "签认状态如何",
        "签认状态是什么",
        "双方确认了吗",
        "验收状态",
        "验收状态是什么",
        "签认版本是多少",
    ),
    "disputes": ("有没有未解决的争议", "还有争议吗", "争议状态如何", "有多少条争议", "有哪些争议"),
}
_INDEX = {phrase: topic for topic, phrases in _QUESTIONS.items() for phrase in phrases}
_GAP_TARGETS = {
    "有没有断流": "media.disconnects",
    "证据完整吗": "evidence_complete",
    "证据是否完整": "evidence_complete",
    "有没有缺图": "missing_evidence_frames",
    "缺了多少帧图片": "missing_evidence_frames",
    "缺失了多少帧证据": "missing_evidence_frames",
    "播出覆盖完整吗": "coverage_complete",
    "有哪些断档": "gaps",
    "时间轴有缺口吗": "gaps",
}
_RULE_NAMES = {
    "min_score": "曝光候选的最低品牌分数",
    "min_area_ratio": "最小面积占比",
    "min_clarity": "最低清晰度",
    "min_duration_ms": "最短曝光时长",
    "full_area_ratio": "满分面积占比",
    "position_floor": "位置权重下限",
    "clutter_penalty": "干扰系数",
}
_STATUS = {
    "queued": "排队中",
    "running": "分析中",
    "finished": "已完成",
    "cancelled": "已取消",
    "failed": "失败",
}
_STATES = {
    "draft": "草稿",
    "pending": "待双方确认",
    "accepted": "双方已确认",
    "returned": "已退回",
    "disputed": "存在未处置争议",
    "stale": "既有签认快照已失效",
}
_ACTIONS = {
    **_STATUS,
    "recovered": "服务重启后中止",
    "revised": "修订报告",
    "exported": "导出报告",
    "export_failed": "导出失败",
    "acceptance.terms": "登记条款",
    "acceptance.publish": "发布签认快照",
    "acceptance.decide": "提交签认意见",
    "acceptance.dispute": "提出争议",
    "acceptance.resolve": "处置争议",
}
_METRICS = {"effective_seconds": "有效曝光", "equivalent_seconds": "等效曝光"}
_CONDITIONS = {"gte": "不少于", "gt": "严格大于"}
_MIB = 1024**2


def _parse(question):
    if type(question) is not str or not 1 <= len(question) <= 120 or not question.strip():
        raise StoreError("请输入 1 至 120 个字符的中文问题")
    if not question.isprintable():
        return "unsupported", None
    value = re.sub(r"[？?。]$", "", question.strip())
    value = re.sub(
        r"^(?:请问|请查询|请告诉我|请查看|查询|查看|我想知道)?(?:当前|本次|该任务的|这个任务的|本任务的)?",
        "",
        value,
        count=1,
    )
    selected = re.fullmatch(
        r"第([1-9][0-9]{0,3})条(?:人工)?复核(?:记录)?(?:的)?(?:依据是什么|依据|详情)", value
    )
    if selected:
        return "reviews", int(selected[1])
    return _INDEX.get(value, "unsupported"), _GAP_TARGETS.get(value)


def _count(value):
    return type(value) is int and 0 <= value < 2**63


def _label(value):
    """只显示简短标识符。原始标题、个人身份、备注、路径等均没有输出入口。"""
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9一-鿿][a-zA-Z0-9一-鿿_.-]{0,47}", value
    ):
        return False
    return not re.search(
        r"(?i)token|secret|passw|bearer|private|cookie|auth|api.?key|credential|密码|密钥|凭据|账号|令牌|[0-9]{11}|[a-f0-9]{24}",
        value,
    )


@dataclass
class _Reply:
    job_id: str
    intent: str
    revision: int | None = None
    seq: int | None = None
    sources: list[dict] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def cite(self, path, value, *, revision=None, seq=None):
        # 仅由字段白名单调用。字符串引用原值，数值、布尔及空列表引用 JSON 字面量。
        if value is not None and type(value) not in (str, int, float, bool) and value != []:
            raise ValueError
        excerpt = value if type(value) is str else json.dumps(value, allow_nan=False)
        if not excerpt.isprintable() or not 0 < len(excerpt) <= 128 or len(self.sources) >= 32:
            raise ValueError
        self.sources.append(
            {
                "field": path,
                "excerpt": _safe(excerpt),
                "revision": self.revision if revision is None else revision,
                "seq": self.seq if seq is None else seq,
            }
        )

    def result(self, answer, *, answered=True):
        if answered and not self.sources:
            raise ValueError
        return {
            "job_id": self.job_id,
            "revision": self.revision,
            "seq": self.seq,
            "intent": self.intent,
            "answered": answered,
            "answer": answer,
            "sources": self.sources,
            "limitations": self.limitations,
        }

    def refuse(self, reason):
        return self.result(reason, answered=False)


@contextmanager
def _reader(store):
    # 不允许创建新库，保留正常 WAL 可见性。所有读取共用同一快照。
    uri = regular(store.path).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=3, isolation_level=None)) as c:
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA trusted_schema=OFF")
        c.execute("PRAGMA query_only=ON")
        c.execute("BEGIN")
        if _version(c) != SCHEMA_VERSION:
            raise StoreConflict("业务库版本已变化，请重新打开本机工作区")
        acceptance._schema(c)
        yield c


def _task(c, reply):
    row = c.execute(
        """SELECT j.video_id,b.source_kind,j.status,coalesce(j.revision,0) AS revision,
        j.processed_frames,j.processed_ms,CASE WHEN length(CAST(j.summary AS BLOB))<=? THEN j.summary END AS summary
        FROM jobs j JOIN broadcasts b ON j.video_id=b.id WHERE j.id=?""",
        (_MIB, reply.job_id),
    ).fetchone()
    if row is None:
        raise StoreNotFound("找不到指定的足球分析任务")
    seq, total = c.execute(
        "SELECT coalesce(max(seq),0),count(*) FROM acceptance_events WHERE job_id=?",
        (reply.job_id,),
    ).fetchone()
    if (
        not _count(row["revision"])
        or not _count(seq)
        or seq != total
        or row["status"] not in _STATUS
    ):
        raise ValueError
    reply.revision, reply.seq = row["revision"], seq
    return row


def _status(job, reply):
    frames, ms = job["processed_frames"], job["processed_ms"]
    if not _count(frames) or not _count(ms):
        raise ValueError
    for key in ("status", "processed_frames", "processed_ms"):
        reply.cite("jobs." + key, job[key])
    version = "尚无报告修订" if not reply.revision else f"报告修订号为 {reply.revision}"
    if reply.revision:
        reply.cite("jobs.revision", reply.revision)
    return reply.result(
        f"任务{_STATUS[job['status']]}，已处理 {frames} 帧，媒体进度 {ms} 毫秒。{version}。"
    )


def _events(c, reply):
    items = []
    rows = c.execute(
        "SELECT seq,action,revision FROM audit WHERE job_id=? ORDER BY seq DESC LIMIT 6",
        (reply.job_id,),
    )
    for seq, action, revision in rows:
        if (
            not _count(seq)
            or action not in _ACTIONS
            or (revision is not None and not _count(revision))
        ):
            reply.limitations.append("未展示无法确认类型的审计事件。")
            continue
        reply.cite(f"audit[seq={seq}].action", action, revision=revision or 0)
        items.append(f"第 {seq} 号{_ACTIONS[action]}")
    if not items:
        return reply.refuse("没有可核对的任务事件。")
    return reply.result("最近的任务事件按新到旧排列，" + "，".join(items) + "。")


# 只摘录分析与验收阶段产生的固定提示，拒绝展示任意导入的备注或模型输出。
_PUBLIC_LIMITS = {
    "单张图片只提供定位与匹配，不计时、不计价。",
    "已按时长上限停止，仅覆盖指定片段。",
    "已达到帧数或记录容量上限，仅统计已分析片段。",
    "已手动结束直播，仅统计结束前已采样的有效片段。",
    "直播有断流，未观察的时间不参与统计。",
    "解码帧数与文件声明不符，播出可能不完整。",
    "使用到达时钟估算时间，不能替代完整播出时间戳。",
    "时间轴有间断或无法确认的尾帧，未补记曝光。",
    "直播只覆盖已接收片段，无法确认完整播出。",
    "缺少源文件摘要，不能完整复核来源。",
    "未加载标志模型，栏面没有候选不能证明没有标志。",
    "无品牌图库，未执行品牌检索。",
    "部分栏面超过切片上限，未检查全部区域。",
    "低于尺寸或面积门槛的栏面区域未执行标志定位。",
    "分析未完整校准，质量与估值仅供试算。",
    "未找到目标品牌的有效曝光证据",
    "分析未校准或缺少校准记录",
    "分析证据不完整",
    "播出覆盖不完整或缺少完整覆盖记录",
    "存在未识别品牌的曝光",
    "存在未处置的争议",
}


def _quote_limits(reply, values, path):
    if not isinstance(values, list):
        return []
    if not values:
        reply.cite(path, [])
        return []
    visible = []
    for i, text in enumerate(values[:24]):
        if not isinstance(text, str) or (
            text not in _PUBLIC_LIMITS
            and not re.fullmatch(r"图片证据预算不足，[0-9]{1,10} 帧只保存分析数据。", text)
        ):
            continue
        if len(visible) == 12:
            break
        visible.append(text)
        reply.cite(f"{path}[{i}]", text)
    if len(visible) != len(values):
        reply.limitations.append("仅摘录可安全展示的限制，完整内容请核对本机原始记录。")
    return visible


def _limits(summary, reply):
    values = summary.get("limitations")
    public = _quote_limits(reply, values, "jobs.summary.limitations")
    if public:
        return reply.result("".join(public))
    if values == []:
        return reply.result("任务摘要的限制清单为空。仍需单独核对证据完整性和验收条件。")
    return reply.refuse("没有可安全引用的报告限制原文，无法判断是否存在其他限制。")


def _coverage_conflict(summary):
    media = summary.get("media", {})
    return (
        media.get("stop_reason", "eof") != "eof"
        or summary.get("gaps")
        or summary.get("gap_ms")
        or any(
            media.get(k)
            for k in (
                "duration_limited",
                "declared_mismatch",
                "clock_estimated",
                "gaps",
                "gap_ms",
                "disconnects",
                "dropped_tails",
            )
        )
    )


def _gaps(summary, reply, target, source_kind):
    facts = []
    live = source_kind in ("stream", "camera")
    media = summary.get("media", {})
    if not live and target == "media.disconnects":
        return reply.refuse("当前任务没有直播接收记录，无法判断直播是否中断。")
    if (summary.get("evidence_complete") is True and summary.get("missing_evidence_frames")) or (
        summary.get("coverage_complete") is True and (live or _coverage_conflict(summary))
    ):
        return reply.refuse("摘要里的完整性标记与缺口数据不一致，无法可靠回答。")
    for name, label, unit in (
        ("missing_evidence_frames", "缺少归档图片", "帧"),
        ("gaps", "时间轴间断", "次"),
        ("gap_ms", "间断时长", "毫秒"),
        ("media.disconnects", "直播断流", "次"),
    ):
        value = summary.get(name)
        if name == "media.disconnects":
            if not live:
                continue
            value = media.get("disconnects")
            if media.get("stop_reason") == "disconnected" and (not _count(value) or not value):
                reply.cite("jobs.summary.media.stop_reason", "disconnected")
                facts.append("直播因断流结束，缺少可信的次数记录")
                if target == name:
                    target = "media.stop_reason"
                continue
        if _count(value):
            reply.cite("jobs.summary." + name, value)
            facts.append(f"{label} {value} {unit}")
    for name, label in (("coverage_complete", "播出覆盖"), ("evidence_complete", "图片证据")):
        value = summary.get(name)
        if type(value) is bool:
            reply.cite("jobs.summary." + name, value)
            facts.append(label + ("完整" if value else "不完整"))
    if not facts:
        return reply.refuse("当前摘要没有可核对的缺口或覆盖记录，无法判断。")
    if target and not any(s["field"] == "jobs.summary." + target for s in reply.sources):
        return reply.refuse("当前摘要未登记所问的具体缺口指标，无法按其他字段推断。")
    reply.limitations.append("以上为分析时的登记值，未重新检查文件。缺失字段不能视为零。")
    return reply.result("，".join(facts) + "。")


def _report(c, job, reply):
    row = c.execute(
        """SELECT CASE WHEN length(CAST(report AS BLOB))<=? THEN report END
        FROM reports WHERE job_id=? AND revision=?""",
        (56 * _MIB, reply.job_id, reply.revision),
    ).fetchone()
    if row is None or row[0] is None:
        return None
    value = json.loads(row[0])
    if value["video_id"] != job["video_id"]:
        raise ValueError
    return value


def _exposure(report, reply):
    fields = {
        "observed_ms": "已观察",
        "board_visible_ms": "广告栏可见",
        "known_ms": "已识别品牌有效曝光画面",
        "unknown_ms": "有未识别品牌的画面",
    }
    if not all(_count(report.get(key)) for key in fields):
        return reply.refuse("当前报告没有完整的时间统计，无法依据原记录回答。")
    for name in fields:
        reply.cite("reports.report." + name, report[name])
    reply.limitations.append(
        "仅统计已分析片段。不同口径可能重叠，不能相加或替代合同指定品牌的曝光。"
    )
    return reply.result(
        "，".join(f"{label} {report[k]} 毫秒" for k, label in fields.items()) + "。"
    )


def _verified_rules(report):
    values = report.get("rules")
    if (
        type(values) is not dict
        or not _label(values.get("version"))
        or set(values) != {"version", *_RULE_NAMES}
        or report.get("rules_fp") != fingerprint_of(values)
    ):
        return None
    Rules(**values)
    return values


def _rules(report, reply):
    values = _verified_rules(report)
    if not values:
        return reply.refuse("规则版本、字段或指纹缺失或不一致，无法确认当前修订的规则。")
    reply.cite("reports.report.rules.version", values["version"])
    reply.cite("reports.report.rules_fp", report["rules_fp"])
    parts = [f"报告修订 {reply.revision} 的曝光规则版本为 {values['version']}"]
    for key, label in _RULE_NAMES.items():
        if reply.intent in ("rules", key):
            reply.cite("reports.report.rules." + key, values[key])
            unit = " 毫秒" if key == "min_duration_ms" else ""
            parts.append(f"{label}为 {values[key]}{unit}")
    reply.limitations.append("规则取自当前报告快照，不能单凭阈值认定模型已校准或合同已达标。")
    return reply.result("，".join(parts) + "。")


_REASONS = {
    "score": "分数不足",
    "area_ratio": "面积占比不足",
    "clarity": "清晰度不足",
    "excluded": "人工排除",
}


def _review_reasons(row, prefix, reply):
    values = []
    for state, label in (("before", "复核前"), ("after", "复核后")):
        codes = row[state].get("reasons", [])
        if type(codes) is not list or len(codes) > 4 or any(x not in _REASONS for x in codes):
            raise ValueError
        if codes:
            reply.cite(prefix + "." + state + ".reasons", json.dumps(codes, separators=(",", ":")))
            values.append(label + "的过滤依据为" + "、".join(_REASONS[x] for x in codes))
    return "".join("，" + v for v in values)


def _reviews(report, reply, selected):
    rows = report.get("reviews")
    if type(rows) is not list:
        return reply.refuse("当前报告未提供人工复核记录。")
    if not rows:
        reply.cite("reports.report.reviews", [])
        return reply.refuse("本次修订没有人工复核记录，无法推断标注依据。")
    if selected and selected > len(rows):
        return reply.refuse("当前报告没有指定序号的人工复核记录。")
    indices = [selected - 1] if selected else range(min(len(rows), 3))
    statements = []
    labels = {"candidate": "候选", "unknown": "品牌未知", "filtered": "已过滤"}
    for i in indices:
        row = rows[i]
        start, end, exclude = row["start_ms"], row["end_ms"], row["exclude"]
        cid = row["candidate_id"]
        evidence = report["evidence"][cid]
        before, after = row["before"]["status"], row["after"]["status"]
        if (
            not _count(start)
            or not _count(end)
            or type(exclude) is not bool
            or evidence.get("id") != cid
            or not _count(evidence["start_ms"])
            or not _count(evidence["end_ms"])
            or not evidence["start_ms"] <= start < end <= evidence["end_ms"]
            or before not in labels
            or after not in labels
        ):
            raise ValueError
        prefix = f"reports.report.reviews[{i}]"
        for key, value in (
            ("start_ms", start),
            ("end_ms", end),
            ("exclude", exclude),
            ("before.status", before),
            ("after.status", after),
        ):
            reply.cite(prefix + "." + key, value)
        part = f"第 {i + 1} 条从 {start} 到 {end} 毫秒，复核前为{labels[before]}，复核后为{labels[after]}"
        part += _review_reasons(row, prefix, reply)
        if exclude and "excluded" not in row["after"].get("reasons", []):
            part += "，已人工排除"
        ref = evidence.get("evidence_ref")
        locator = re.fullmatch(r"(frame:[0-9]{1,12}):logo:[0-9]{1,10}", cid)
        if locator and locator[1] != ref:
            raise ValueError
        if (
            (locator or _label(cid))
            and type(ref) is str
            and re.fullmatch(r"frame:[0-9]{1,12}", ref)
        ):
            reply.cite(f'reports.report.evidence["{cid}"].evidence_ref', ref)
            part += f"，原帧号为 {ref[6:]}"
        statements.append(part + "。")
    if not selected and len(rows) > 3:
        reply.limitations.append("仅列前三条，可按序号单独查询一条复核依据。")
    reply.limitations.append(
        "仅引用复核状态、已登记的过滤依据与证据定位。不披露操作人或自由文本，不推断人工判断原因。"
    )
    return reply.result("".join(statements))


def _bounded(c, job_id):
    # 验收服务会完整核验历次签认快照，先按本任务字节数限制交互式读取。
    base = c.execute(
        """SELECT length(CAST(j.config AS BLOB))+length(CAST(o.observations AS BLOB))
        +length(CAST(r.report AS BLOB)) FROM jobs j JOIN originals o ON o.job_id=j.id
        JOIN reports r ON r.job_id=j.id AND r.revision=j.revision WHERE j.id=?""",
        (job_id,),
    ).fetchone()
    history = c.execute(
        """SELECT coalesce(sum(length(CAST(snapshot AS BLOB))),0)
        FROM acceptance_publications WHERE job_id=?""",
        (job_id,),
    ).fetchone()[0]
    events = c.execute(
        """SELECT coalesce(sum(length(CAST(payload AS BLOB))),0)
        FROM acceptance_events WHERE job_id=?""",
        (job_id,),
    ).fetchone()[0]
    return base is not None and base[0] + history + events <= 96 * _MIB


def _disputes(view, reply):
    disputes = view["disputes"]
    if not disputes:
        reply.cite("acceptance.disputes", [])
        return reply.result("当前任务没有登记争议。")
    for i, row in enumerate(disputes[:5]):
        number, resolution = row["dispute_id"], row["resolution"]
        if not _count(number) or resolution not in (None, "corrected", "dismissed"):
            raise ValueError
        reply.cite(f"acceptance.disputes[{i}].dispute_id", number, seq=number)
        reply.cite(f"acceptance.disputes[{i}].resolution", resolution)
    if len(disputes) > 5:
        reply.limitations.append("仅列前五条争议的来源，不摘录当事人或理由。")
    opened = sum(d["resolution"] is None for d in disputes)
    return reply.result(f"共登记 {len(disputes)} 条争议，其中 {opened} 条尚未处置。")


def _terms(view, body, reply):
    terms = acceptance._terms(view["terms"])
    seq = body["terms_seq"]
    event = view["events"][seq - 1]
    if (
        event["action"] != "terms"
        or event["payload"] != terms
        or not _count(event["revision"])
        or not 1 <= event["revision"] <= reply.revision
        or terms["video_id"] != body["report"]["video_id"]
    ):
        raise ValueError
    if not _label(terms["brand_id"]):
        return reply.refuse("无法安全引用目标品牌标识，请在本机核对当前合同条款。")
    for name in ("brand_id", "metric", "condition", "minimum_seconds"):
        reply.cite(
            f"acceptance_events[seq={seq}].payload.{name}",
            terms[name],
            revision=event["revision"],
            seq=seq,
        )
    condition = _CONDITIONS[terms["condition"]]
    metric = _METRICS[terms["metric"]]
    text = f"当前登记的第 {seq} 号条款事件要求品牌 {terms['brand_id']} 的{metric}{condition} {terms['minimum_seconds']} 秒。"
    reply.limitations.append("来源是本机结构化条款，没有合同原件页码。")
    state = view["state"]
    if reply.intent == "terms":
        return reply.result(text + f"当前签认状态为{_STATES[state]}。")
    if state != "accepted":
        return reply.refuse(f"当前签认状态为{_STATES[state]}，不能据此判断本次合同是否达标。")
    limits = _quote_limits(reply, view["limitations"], "acceptance.limitations")
    if view["limitations"]:
        reply.limitations.extend(limits)
        return reply.refuse("验收记录仍有分析限制，无法判断合同是否达标。")
    outcome = view["result"]
    summary = body["summary"]
    report = body["report"]
    evidence = body["evidence"]
    if not (
        view["current"]["revision"] == reply.revision
        and view["current"]["snapshot"]["result"] == outcome
        and type(outcome["met"]) is bool
        and evidence["source_sha256"]
        and evidence["frames_sha256"]
        and _verified_rules(report)
        and summary.get("media", {}).get("stop_reason") == "eof"
        and not _coverage_conflict(summary)
        and summary.get("limitations") == []
        and all(
            summary.get(key) is True
            for key in ("calibrated", "coverage_complete", "evidence_complete")
        )
        and all(
            _count(summary.get(key)) and summary[key] == 0
            for key in ("missing_evidence_frames", "gaps", "gap_ms")
        )
        and _count(report.get("unknown_ms"))
        and report["unknown_ms"] == 0
        and not summary.get("unsearched_ms")
        and not summary.get("unknown_brand_ms")
    ):
        return reply.refuse("缺少当前修订的完整覆盖、校准或证据记录，无法确认达标结论。")
    value = outcome["observed_seconds"]
    if type(value) is not str or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError
    reply.cite("acceptance.result.observed_seconds", value)
    reply.cite("acceptance.result.met", outcome["met"])
    reply.cite("reports.report.rules.version", report["rules"]["version"])
    reply.cite("reports.report.rules_fp", report["rules_fp"])
    reply.limitations.append(
        "只转述当前已确认快照的技术核验结果，不重新读取原片或核验签章，不作法律或付款判断。"
    )
    conclusion = "达到" if outcome["met"] else "未达到"
    return reply.result(text + f"本次已确认快照登记 {value} 秒，{conclusion}约定门槛。")


def _contract(c, service, reply, video_id):
    if reply.seq > 4096 or not _bounded(c, reply.job_id):
        return reply.refuse("任务验收记录过大或不完整，无法在本次查询内核对。")
    # 复用 AcceptanceService.get 的同一读取和核验过程，不另开一次事务。
    with acceptance._validate():
        view, body = acceptance._view(c, reply.job_id, service.ready)
    if (
        view["revision"] != reply.revision
        or view["seq"] != reply.seq
        or view["state"] not in _STATES
        or (body is not None and body["report"]["video_id"] != video_id)
    ):
        raise ValueError
    reply.cite("acceptance.state", view["state"])
    active = view["current"]
    version = ""
    if active:
        if not _count(active["version"]):
            raise ValueError
        published = next(
            (
                e
                for e in reversed(view["events"])
                if e["action"] == "publish" and e["version"] == active["version"]
            ),
            None,
        )
        if (
            not published
            or published["revision"] != active["revision"]
            or not _count(active["revision"])
        ):
            raise ValueError
        reply.cite(
            "acceptance.current.version",
            active["version"],
            revision=active["revision"],
            seq=published["seq"],
        )
        version = f"最近发布的签认快照为第 {active['version']} 版。"
    if reply.intent == "acceptance":
        return reply.result(f"当前签认状态为{_STATES[view['state']]}。" + version)
    if reply.intent == "disputes":
        return _disputes(view, reply)
    if not body or not view["terms"]:
        return reply.refuse("当前任务没有登记合同条款，无法推断合同要求或达标情况。")
    return _terms(view, body, reply)


def _query(c, service, reply, selected, expected_revision, expected_seq):
    job = _task(c, reply)
    if (expected_revision is not None and reply.revision != expected_revision) or (
        expected_seq is not None and reply.seq != expected_seq
    ):
        raise StoreConflict("报告修订或验收序号已变化，请刷新当前任务")
    topic = reply.intent
    if topic == "status":
        return _status(job, reply)
    if topic == "events":
        return _events(c, reply)
    if job["status"] != "finished" or not reply.revision:
        reply.cite("jobs.status", job["status"])
        return reply.refuse("任务尚无完成的报告，无法依据本次记录回答。")
    if job["summary"] is None:
        return reply.refuse("任务摘要超过本次查询的读取上限。")
    summary = json.loads(job["summary"])
    if topic == "assessment" and job["source_kind"] not in ("file", "video"):
        return reply.refuse("单图或直播片段不能单独证明整场合同达标。")
    if topic in ("terms", "assessment", "acceptance", "disputes"):
        return _contract(c, service, reply, job["video_id"])
    if topic == "limitations":
        return _limits(summary, reply)
    if topic == "gaps":
        return _gaps(summary, reply, selected, job["source_kind"])
    if job["source_kind"] == "image":
        reply.cite("broadcasts.source_kind", "image")
        return reply.refuse("单图任务只提供定位，不据此推断曝光时长或曝光复核规则。")
    report = _report(c, job, reply)
    if report is None:
        return reply.refuse("当前报告缺失或超过本次查询的读取上限。")
    if topic == "exposure":
        return _exposure(report, reply)
    if topic == "reviews":
        return _reviews(report, reply, selected)
    if topic in ("rules", "version") or topic in _RULE_NAMES:
        return _rules(report, reply)
    raise ValueError


class FootballInquiry:
    """接收当前工作区已经初始化的任务服务。鉴权由受控的本机调用入口完成。"""

    def __init__(self, jobs: FootballJobs):
        if (
            not isinstance(jobs.store, FootballStore)
            or not isinstance(jobs.acceptance, acceptance.AcceptanceService)
            or jobs.acceptance.store is not jobs.store
        ):
            raise StoreError("任务与签认服务必须属于同一个本机业务库")
        self._store = jobs.store
        self._acceptance = jobs.acceptance

    def ask(
        self,
        job_id: str,
        question: str,
        *,
        expected_revision: int | None = None,
        expected_seq: int | None = None,
    ) -> dict:
        """只读单任务查询。拒答不回显问题，版本条件不一致时拒绝混用快照。"""
        if type(job_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise StoreNotFound("任务编号无效")
        if any(v is not None and not _count(v) for v in (expected_revision, expected_seq)):
            raise StoreError("修订与验收序号应为非负整数")
        topic, selected = _parse(question)
        reply = _Reply(job_id, topic)
        if topic == "unsupported":
            return reply.refuse(
                "只支持当前任务的进度、证据、报告、复核、规则和条款查询。无法推断其他信息，也不会执行操作。"
            )
        try:
            with _reader(self._store) as c:
                return _query(c, self._acceptance, reply, selected, expected_revision, expected_seq)
        except (StoreNotFound, StoreConflict):
            raise
        except (
            StoreError,
            ConfigError,
            sqlite3.Error,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
            ZeroDivisionError,
        ):
            raise StoreConflict("指定任务的来源记录无法核对，请检查本机业务库和当前版本") from None

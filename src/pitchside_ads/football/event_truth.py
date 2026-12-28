"""逐播出、逐片段的人工曝光发生表。原始标注与仲裁分开存放，不读模型或报告。"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.brand_gallery import IDENTIFIER
from pitchside_ads.football.export_verify import DIGEST, _safe, digest
from pitchside_ads.football.tracks import check_span

KINDS = ("play", "replay", "insert", "pre_match", "post_match", "missing", "unclassified")
REVIEWED = {"complete", "no_brand"}
INVALID = (
    KeyError,
    IndexError,
    AttributeError,
    ValueError,
    TypeError,
    ArithmeticError,
    RecursionError,
    OSError,
)
MAX_INTERVALS = 100_000


def require(ok, message):
    if not ok:
        raise ConfigError(message)


def identifier(value):
    return type(value) is str and len(value) <= 128 and IDENTIFIER.fullmatch(value)


def sha(value):
    return type(value) is str and DIGEST.fullmatch(value)


def fields(data, keys, what):
    require(type(data) is dict and set(data) == set(keys), f"{what}字段不完整或有未登记字段")


def sheet_digest(truth: dict, sheet: dict) -> str:
    """单份原表的规范内容摘要同时绑定播出源和标注协议。"""
    return digest(
        {"source": truth["source"], "protocol_ref": truth["protocol_ref"], "sheet": sheet}
    )


def _event_rows(clip, seen):
    by_placement = defaultdict(list)
    for item in clip["events"]:
        fields(
            item,
            ("id", "start_ms", "end_ms", "brand_id", "placement_id", "occlusion"),
            "人工发生记录",
        )
        check_span(item["start_ms"], item["end_ms"])
        require(
            all(identifier(item[k]) for k in ("id", "brand_id", "placement_id"))
            and item["id"] not in seen
            and clip["start_ms"] <= item["start_ms"] < item["end_ms"] <= clip["end_ms"]
            and item["occlusion"] in ("clear", "partial", "unknown"),
            "人工区间的编号、品牌、位置、遮挡或时间无效",
        )
        seen.add(item["id"])
        by_placement[item["placement_id"]].append((item["start_ms"], item["end_ms"]))
    for occurrences in by_placement.values():
        end = 0
        for a, b in sorted(occurrences):
            require(a >= end, "同一广告位的人工区间冲突，须按具体位置拆分或人工裁定")
            end = b


def _clips(rows, source):
    require(type(rows) is list and 0 < len(rows) <= MAX_INTERVALS, "缺少分段时间轴或片段过多")
    cursor = source["start_ms"]
    cuts_count = 0
    clips = set()
    events = set()
    for row in rows:
        fields(row, ("id", "start_ms", "end_ms", "kind", "review", "events", "cuts_ms"), "人工片段")
        require(identifier(row["id"]) and row["id"] not in clips, "片段编号无效或重复")
        clips.add(row["id"])
        a, b = row["start_ms"], row["end_ms"]
        check_span(a, b)
        require(
            a == cursor and b <= source["end_ms"], "片段须连续覆盖指定源时间范围，缺失时需明确标出"
        )
        cursor = b
        kind, review = row["kind"], row["review"]
        require(
            kind in KINDS
            and review in (*REVIEWED, "uncertain", "unreviewed")
            and (kind not in ("missing", "unclassified") or review not in REVIEWED),
            "须明确片段性质和核对范围，缺失和无法分类的片段不能充当负例",
        )
        cuts = row["cuts_ms"]
        require(type(cuts) is list and type(row["events"]) is list, "须显式列出切镜边界与人工区间")
        cuts_count += len(cuts)
        require(
            cuts_count + len(events) + len(row["events"]) <= MAX_INTERVALS, "人工记录超过核对上限"
        )
        previous = a
        for point in cuts:
            require(type(point) is int and previous < point < b, "人工切镜点应在片段内部严格递增")
            previous = point
        require(
            bool(row["events"]) == (review == "complete"), "有品牌、确认无品牌和未复核须分别标记"
        )
        _event_rows(row, events)
    require(cursor == source["end_ms"], "人工时间轴未覆盖登记终点")


def _validate(data):
    _safe(data)
    keys = {"schema", "source", "protocol_ref", "sheets"}
    require(
        type(data) is dict and set(data) in (keys, keys | {"adjudication"}),
        "须提供来源、协议与原始标注",
    )
    require(
        data["schema"] == "football-event-truth-v1" and identifier(data["protocol_ref"]),
        "标注协议无效",
    )
    source = data["source"]
    fields(
        source,
        ("broadcast_id", "match_id", "source_sha256", "time_base", "start_ms", "end_ms"),
        "播出来源",
    )
    require(
        identifier(source["broadcast_id"])
        and identifier(source["match_id"])
        and sha(source["source_sha256"])
        and source["time_base"] in ("pts", "opencv_pos_msec"),
        "须指定比赛、播出、源录像摘要与实测毫秒时间基准",
    )
    check_span(source["start_ms"], source["end_ms"])
    sheets = data["sheets"]
    require(type(sheets) is list and 1 <= len(sheets) <= 2, "支持单份标注或两份分别记录的标注")
    views = []
    operators = set()
    limits = ["independence_unverified"]
    for sheet in sheets:
        fields(sheet, ("operator", "method", "clips"), "原始标注")
        name = sheet["operator"]
        require(identifier(name) and name.casefold() not in operators, "标注人编号重复或无效")
        operators.add(name.casefold())
        require(sheet["method"] in ("independent", "assisted", "unspecified"), "须注明标注依据")
        _clips(sheet["clips"], source)
        views.append({**sheet, "role": "annotation", "sha256": sheet_digest(data, sheet)})
    if any(sheet["method"] != "independent" for sheet in sheets):
        limits.append("annotation_not_declared_independent")
    decision = data.get("adjudication")
    if decision is None:
        mode = "single" if len(sheets) == 1 else "unresolved"
        limits.append("single_annotation" if len(sheets) == 1 else "no_adjudication")
    else:
        fields(decision, ("operator", "reason", "sheet_sha256", "clips"), "仲裁")
        operator = decision["operator"]
        reason = decision["reason"]
        require(
            len(sheets) == 2
            and identifier(operator)
            and operator.casefold() not in operators
            and type(reason) is str
            and 0 < len(reason.strip()) <= len(reason) <= 240
            and reason.isprintable()
            and decision["sheet_sha256"] == [v["sha256"] for v in views],
            "仲裁须由第三人注明理由并绑定两份原始标注及来源",
        )
        _clips(decision["clips"], source)
        mode = "adjudicated"
        views.append(
            {
                "role": "adjudication",
                "operator": operator,
                "method": "adjudicated",
                "clips": decision["clips"],
                "sha256": sheet_digest(data, decision),
            }
        )
    return {
        "source": source,
        "protocol_ref": data["protocol_ref"],
        "mode": mode,
        "limitations": limits,
        "diagnostic_only": True,
        "references": views,
        "adjudication": {k: v for k, v in decision.items() if k != "clips"} if decision else None,
    }


def validate_truth(truth: dict) -> dict:
    """校验并保留各自来源。没有仲裁时不会替用户选择任何一份原始表。"""
    try:
        return deepcopy(_validate(truth))
    except INVALID:
        raise ConfigError("人工标注包含非法字段、来源或时间范围") from None

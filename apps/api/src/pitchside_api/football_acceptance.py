"""Local, append-only acceptance records for one broadcast report per job."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import unicodedata
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal, localcontext
from fractions import Fraction
from urllib.parse import unquote

from pitchside_api.football_store import (
    FootballStore,
    StoreConflict,
    StoreError,
    StoreNotFound,
    _audit,
    _job,
    _linked_candidates,
    _now,
    _safe,
    _span,
    _text,
)


class AcceptanceDenied(StoreError):
    """The supplied credentials do not authorize this acceptance operation."""


# Keep an extension version so existing FootballStore backups and migrations stay valid.
_DDL = {
    "acceptance_schema": """CREATE TABLE acceptance_schema (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL)""",
    "acceptance_publications": """CREATE TABLE acceptance_publications (
        job_id TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
        revision INTEGER NOT NULL, sha256 TEXT NOT NULL, snapshot TEXT NOT NULL,
        PRIMARY KEY(job_id,version),
        FOREIGN KEY(job_id, revision) REFERENCES reports(job_id,revision))""",
    "acceptance_events": """CREATE TABLE acceptance_events (
        job_id TEXT NOT NULL, seq INTEGER NOT NULL CHECK(seq>0), revision INTEGER NOT NULL,
        action TEXT NOT NULL CHECK(action IN ('terms','dispute','resolve','publish','decide')),
        role TEXT NOT NULL CHECK(role IN ('DRAFT','ISSUER','A','B')),
        actor TEXT NOT NULL, at TEXT NOT NULL, payload TEXT NOT NULL, version INTEGER,
        PRIMARY KEY(job_id,seq), UNIQUE(job_id,version,role), UNIQUE(job_id,version,actor),
        CHECK((action IN ('publish','decide')) = (version IS NOT NULL)),
        FOREIGN KEY(job_id,revision) REFERENCES reports(job_id,revision),
        FOREIGN KEY(job_id,version) REFERENCES acceptance_publications(job_id,version))""",
}
for _table in ("acceptance_events", "acceptance_publications"):
    # SQLite REPLACE may skip DELETE triggers unless recursive_triggers is enabled.
    _name = f"{_table}_no_replace"
    _condition = "version=NEW.version"
    if _table == "acceptance_events":
        _condition = "(seq=NEW.seq OR (version=NEW.version AND (actor=NEW.actor OR role=NEW.role)))"
    _DDL[_name] = (
        f"CREATE TRIGGER {_name} BEFORE INSERT ON {_table} "
        f"WHEN EXISTS (SELECT 1 FROM {_table} WHERE job_id=NEW.job_id AND {_condition}) "
        "BEGIN SELECT RAISE(ABORT,'append only'); END"
    )
    for _op in ("UPDATE", "DELETE"):
        _name = f"{_table}_no_{_op.lower()}"
        _DDL[_name] = (
            f"CREATE TRIGGER {_name} BEFORE {_op} ON {_table} "
            "BEGIN SELECT RAISE(ABORT,'append only'); END"
        )


def _schema(c, *, initialize=False):
    installed = dict(c.execute("SELECT name,sql FROM sqlite_master WHERE name GLOB 'acceptance_*'"))
    if not installed and initialize:
        for sql in _DDL.values():
            c.execute(sql)
        c.execute("INSERT INTO acceptance_schema VALUES(1,1)")
        return
    if installed != _DDL or [
        tuple(row) for row in c.execute("SELECT * FROM acceptance_schema")
    ] != [(1, 1)]:
        raise StoreError("验收结构版本不兼容或表和保护触发器不完整")


def _json(value):
    try:
        raw = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        raw.encode("utf-8")
        return raw
    except (ValueError, TypeError, RecursionError, UnicodeError):
        raise StoreError("验收数据须为有效 JSON") from None


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


_DIGEST = re.compile(r"[a-f0-9]{64}")
_PRIVATE_PATH = re.compile(
    r"(?:^|[\s=(\[])(?:[a-zA-Z]:[/\\]|[/\\]{1,2}[^/\\]|~[/\\])|(?:^|[/\\])\.\.(?:[/\\]|$)"
)
_CREDENTIAL_FIELD = re.compile(
    r"(?i)(?:password|passwd|secret|token|cookie|authorization|credential|api[_-]?key|private[_-]?key)"
)


def _portable(obj):
    """Allow relative evidence references, reject endpoints, secrets and local absolute paths."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or _CREDENTIAL_FIELD.search(k):
                raise StoreError("报告不得带入凭据字段")
            _portable(k)
            _portable(v)
    elif isinstance(obj, list):
        for item in obj:
            _portable(item)
    elif isinstance(obj, str):
        s = unquote(unquote(_safe(obj)))
        if _PRIVATE_PATH.search(s) or s.casefold().startswith("file:"):
            raise StoreError("验收材料只允许相对证据引用，不能含本机路径")


def _field(value, size=256):
    value = _text(value)
    if value.strip() != value or len(value) > size or not value.isprintable():
        raise StoreError("文本长度、空格或控制字符无效")
    _portable(value)
    return value


def _identity(value):
    return "".join(unicodedata.normalize("NFKC", _field(value)).casefold().split())


def _integer(value, low=1):
    if type(value) is not int or value < low:
        raise StoreError("验收版本、序号或时长无效")
    return value


def _timestamp(value):
    if datetime.fromisoformat(_field(value)).tzinfo is None:
        raise StoreError("验收时间须包含时区")
    return value


def _terms(value):
    if not isinstance(value, dict) or set(value) != {
        "contract_id",
        "video_id",
        "brand_id",
        "party_a",
        "party_b",
        "metric",
        "condition",
        "minimum_seconds",
    }:
        raise StoreError("合同条款字段不完整或包含未知字段")
    for key in ("contract_id", "video_id", "brand_id"):
        _field(value[key])
    for key in ("party_a", "party_b"):
        party = value[key]
        if not isinstance(party, dict) or set(party) != {"id", "name"}:
            raise StoreError("须提供双方身份及名称")
        _field(party["id"])
        _field(party["name"])
    if _identity(value["party_a"]["id"]) == _identity(value["party_b"]["id"]):
        raise StoreError("甲乙方须为不同账号")
    if value["metric"] not in ("effective_seconds", "equivalent_seconds") or value[
        "condition"
    ] not in ("gte", "gt"):
        raise StoreError("不支持的曝光口径或比较条件")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", _field(value["minimum_seconds"], 64)):
        raise StoreError("约定秒数须为非负十进制文本")
    return value


def _credentials():
    entries = {}
    try:
        for role in ("ISSUER", "A", "B"):
            prefix = f"PITCHSIDE_FOOTBALL_ACCEPTANCE_{role}_"
            actor = _field(os.environ[prefix + "ID"])
            digest = os.environ[prefix + "TOKEN_SHA256"].lower()
            if not _DIGEST.fullmatch(digest):
                return {}
            entries[role] = (actor, digest)
        if (
            len({_identity(actor) for actor, _ in entries.values()}) != 3
            or len({d for _, d in entries.values()}) != 3
            or {hashlib.sha256(a.encode()).hexdigest() for a, _ in entries.values()}
            & {d for _, d in entries.values()}
        ):
            return {}
    except (KeyError, StoreError):
        return {}
    return entries


def _private_material(encoded, credential, accounts):
    if not credential:
        return
    # Check the escaped JSON representation as well, including quotes and backslashes.
    secret = _json(credential)
    if (secret[1:-1] if len(credential) >= 8 else secret) in encoded or any(
        digest in encoded for _, digest in accounts.values()
    ):
        raise StoreError("不能将凭据写入验收材料")


def _seconds(value):
    with localcontext() as ctx:
        ctx.prec = 36
        return format(Decimal(value.numerator) / Decimal(value.denominator) / 1000, "f")


def _durations(report, brand_id):
    rows = [row for row in report["brands"] if row["brand_id"] == brand_id]
    if not rows or not rows[0]["intervals"]:
        return None, None
    if len(rows) != 1:
        raise StoreError("目标品牌重复")
    row = rows[0]
    actual = last = 0
    weighted = Fraction()
    for span in row["intervals"]:
        start, last = _span(span, last)
        _linked_candidates(span, report["evidence"])
        actual += last - start
        value = span["equivalent_ms"]
        if type(value) not in (float, int) or not 0 <= value <= last - start:
            raise StoreError("区间等效时长无效")
        exact = Fraction(str(value))
        segments = span["segments"]
        if any("quality_fraction" in seg for seg in segments):
            exact = Fraction()
            for seg in segments:
                q = seg["quality_fraction"]
                if not isinstance(q, str) or not re.fullmatch(
                    r"[0-9]{1,512}(?:/[1-9][0-9]{0,511})?", q
                ):
                    raise StoreError("质量分数无效")
                f = Fraction(q)
                if f > 1:
                    raise StoreError("质量分数超出范围")
                exact += f * (seg["end_ms"] - seg["start_ms"])
            if not math.isclose(float(exact), value, rel_tol=1e-12, abs_tol=1e-9):
                raise StoreError("分段折算与区间等效时长不符")
        weighted += exact
    if row.get("duration_ms", actual) != actual or not math.isclose(
        row.get("equivalent_ms", float(weighted)), float(weighted), rel_tol=1e-12, abs_tol=1e-9
    ):
        raise StoreError("品牌汇总与区间时长不符")
    return actual, weighted


def _assessment(terms, report, summary, disputes):
    if report["video_id"] != terms["video_id"]:
        raise StoreError("合同与报告播出不匹配")
    actual, weighted = _durations(report, terms["brand_id"])
    limitations = []
    if actual is None:
        limitations.append("未找到目标品牌的有效曝光证据")
    if summary.get("calibrated") is not True:
        limitations.append("分析未校准或缺少校准记录")
    if summary.get("evidence_complete", True) is not True:
        limitations.append("分析证据不完整")
    if summary.get("coverage_complete") is not True or any(
        summary.get(k, 0) != 0 or type(summary.get(k, 0)) is not int for k in ("gap_ms", "gaps")
    ):
        limitations.append("播出覆盖不完整或缺少完整覆盖记录")
    if report.get("unknown_ms") or report.get("unknown"):
        limitations.append("存在未识别品牌的曝光")
    if any(d["resolution"] is None for d in disputes):
        limitations.append("存在未处置的争议")
    extra = summary.get("limitations", [])
    if not isinstance(extra, list) or not all(isinstance(s, str) and s.strip() for s in extra):
        raise StoreError("分析限制应为文本列表")
    limitations = list(dict.fromkeys([*limitations, *extra]))
    metric = terms["metric"]
    count = actual if metric == "effective_seconds" else weighted
    minimum = Fraction(terms["minimum_seconds"]) * 1000
    met = (
        None
        if limitations
        else (count >= minimum if terms["condition"] == "gte" else count > minimum)
    )
    return limitations, {
        "brand_id": terms["brand_id"],
        "metric": metric,
        "condition": terms["condition"],
        "minimum_seconds": terms["minimum_seconds"],
        "met": met,
        "effective_seconds": _seconds(actual) if actual is not None else None,
        "equivalent_seconds": _seconds(weighted) if weighted is not None else None,
        "observed_seconds": _seconds(count) if count is not None else None,
    }


def _digest_or_none(value):
    return value if isinstance(value, str) and _DIGEST.fullmatch(value) else None


def _content(
    job_id, revision, terms, terms_seq, disputes, config, summary, report, observations_sha256
):
    limitations, result = _assessment(terms, report, summary, disputes)
    evidence = {
        "source_sha256": _digest_or_none(summary.get("source_sha256")),
        "frames_sha256": _digest_or_none(summary.get("frames_sha256")),
        "observations_sha256": observations_sha256,
        "candidates": len(report["evidence"]),
        "candidates_sha256": _sha(report["evidence"]),
        "reviews_sha256": _sha(report.get("reviews", [])),
        "config_sha256": _sha(config),
        "summary_sha256": _sha(summary),
        "rules_sha256": _sha(report.get("rules", {})),
        "rates_sha256": _sha(report.get("rates", [])),
        "stages_sha256": _sha(summary.get("stages", {})),
        "models_sha256": _sha(config.get("models", {})),
        "brand_sha256": _sha(config.get("brand", {})),
    }
    return {
        "job_id": job_id,
        "revision": revision,
        "terms": terms,
        "terms_seq": terms_seq,
        "disputes": disputes,
        "config": config,
        "summary": summary,
        "report": report,
        "report_sha256": _sha(report),
        "evidence": evidence,
        "limitations": limitations,
        "result": result,
    }


def _decision_state(decisions):
    if any(d["decision"] == "return" for d in decisions):
        return "returned"
    return "accepted" if len(decisions) == 2 else "pending"


def _decision(snapshot, sha256, role, actor, decision, reason, at):
    if role not in ("A", "B") or actor != snapshot["terms"][f"party_{role.lower()}"]["id"]:
        raise AcceptanceDenied("只有合同中的对应当事人可提交意见")
    if decision not in ("confirm", "return"):
        raise StoreError("意见须为确认或退回")
    if decision == "return" or reason != "":
        _field(reason, 2000)
    return {
        "actor": actor,
        "role": role,
        "decision": decision,
        "reason": reason,
        "at": _timestamp(at),
        "version": snapshot["version"],
        "revision": snapshot["revision"],
        "sha256": sha256,
    }


def _check_decisions(snapshot, sha256, decisions):
    if not isinstance(decisions, list) or len(decisions) > 2:
        raise StoreError("验收意见数量无效")
    seen = set()
    for d in decisions:
        expected = _decision(
            snapshot, sha256, d["role"], d["actor"], d["decision"], d["reason"], d["at"]
        )
        if _json(expected) != _json(d) or d["role"] in seen or "returned" in seen:
            raise StoreError("验收意见重复、顺序错误或关联不一致")
        seen.add(d["role"])
        if d["decision"] == "return":
            seen.add("returned")


def _bundle(publication, seq, status):
    snap = publication["snapshot"]
    fields = {
        "schema_version": 1,
        "kind": "football-acceptance",
        "job_id": snap["job_id"],
        "seq": seq,
        "revision": snap["revision"],
        "version": snap["version"],
        "sha256": publication["sha256"],
        "report_sha256": snap["report_sha256"],
        "source_sha256": snap["evidence"]["source_sha256"],
        "frames_sha256": snap["evidence"]["frames_sha256"],
        "status": status,
        "snapshot": snap,
        "decisions": publication["decisions"],
    }
    return {**fields, "bundle_sha256": _sha(fields)}


@contextmanager
def _validate():
    try:
        yield
    except (
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
        ZeroDivisionError,
    ):
        raise StoreError("验收记录、报告或导出包结构无效") from None


def _check_disputes(disputes, revision, seq):
    if not isinstance(disputes, list):
        raise StoreError("争议记录格式无效")
    last = 0
    for item in disputes:
        number = _integer(item["dispute_id"])
        before = _integer(item["revision"])
        after = _integer(item["resolved_revision"])
        if (
            not last < number < seq
            or not before <= after <= revision
            or item["role"] not in ("A", "B")
            or item["resolution"] not in ("corrected", "dismissed")
            or (item["resolution"] == "corrected" and before == after)
        ):
            raise StoreError("争议编号或修订关系不一致")
        for key in ("actor", "resolved_by", "reason", "resolution_reason"):
            _field(item[key], 2000)
        for key in ("at", "resolved_at"):
            _timestamp(item[key])
        last = number


def verify_export(bundle: dict) -> dict:
    """Verify internal consistency only. A new hash cannot authenticate the issuer."""
    with _validate():
        _portable(bundle)
        snap = bundle["snapshot"]
        seq = _integer(bundle["seq"])
        terms = _terms(snap["terms"])
        if _identity(snap["issuer"]) in {_identity(terms[k]["id"]) for k in ("party_a", "party_b")}:
            raise StoreError("出具人不能同时为合同签认人")
        obs = snap["evidence"]["observations_sha256"]
        _check_disputes(snap["disputes"], snap["revision"], seq)
        if not _digest_or_none(obs):
            raise StoreError("观察摘要无效")
        body = _content(
            _field(snap["job_id"]),
            _integer(snap["revision"]),
            terms,
            _integer(snap["terms_seq"]),
            snap["disputes"],
            snap["config"],
            snap["summary"],
            snap["report"],
            obs,
        )
        expected = {
            **body,
            "content_sha256": _sha(body),
            "issuer": snap["issuer"],
            "published_at": _timestamp(snap["published_at"]),
            "version": _integer(snap["version"]),
        }
        sha256 = _sha(expected)
        decisions = bundle["decisions"]
        _check_decisions(expected, sha256, decisions)
        status = bundle["status"]
        if status not in (_decision_state(decisions), "stale", "disputed") or seq < snap[
            "terms_seq"
        ] + 1 + len(decisions):
            raise StoreError("验收状态或序号与意见不符")
        pub = {"snapshot": expected, "sha256": sha256, "decisions": decisions}
        if _json(bundle) != _json(_bundle(pub, seq, status)):
            raise StoreError("导出包摘要、指标或内容不一致")
        return {
            "valid": True,
            "job_id": snap["job_id"],
            "version": snap["version"],
            "revision": snap["revision"],
            "sha256": sha256,
            "status": status,
        }


def _view(c, job_id, ready):
    job = _job(c, job_id)
    revision = job["revision"]
    terms = None
    terms_seq = 0
    disputes = {}
    events = []
    decisions = {}
    for r in c.execute("SELECT * FROM acceptance_events WHERE job_id=? ORDER BY seq", (job_id,)):
        e = dict(r)
        data = e["payload"] = json.loads(e["payload"])
        if e["seq"] != len(events) + 1:
            raise StoreError("验收事件序号不连续")
        events.append(e)
        action = e["action"]
        if action == "terms":
            terms = data
            terms_seq = e["seq"]
        elif action == "dispute":
            disputes[e["seq"]] = {
                "dispute_id": e["seq"],
                "actor": e["actor"],
                "role": e["role"],
                "revision": e["revision"],
                "at": e["at"],
                **data,
                "resolution": None,
            }
        elif action == "resolve":
            disputes[data["dispute_id"]].update(
                resolution=data["resolution"],
                resolution_reason=data["reason"],
                resolved_by=e["actor"],
                resolved_at=e["at"],
                resolved_revision=e["revision"],
            )
        elif action == "publish":
            decisions[e["version"]] = []
        elif action == "decide":
            decisions[e["version"]].append(
                {
                    **data,
                    "actor": e["actor"],
                    "role": e["role"],
                    "at": e["at"],
                    "version": e["version"],
                    "revision": e["revision"],
                }
            )
    disputes = list(disputes.values())
    opened = any(d["resolution"] is None for d in disputes)
    body = None
    if revision and terms:
        config, observations, report = c.execute(
            """
            SELECT j.config,o.observations,r.report FROM jobs j JOIN originals o ON o.job_id=j.id
            JOIN reports r ON r.job_id=j.id AND r.revision=j.revision WHERE j.id=?""",
            (job_id,),
        ).fetchone()
        body = _content(
            job_id,
            revision,
            terms,
            terms_seq,
            disputes,
            json.loads(config),
            job["summary"],
            json.loads(report),
            _sha(json.loads(observations)),
        )
    history = []
    for r in c.execute(
        "SELECT * FROM acceptance_publications WHERE job_id=? ORDER BY version", (job_id,)
    ):
        p = dict(r)
        snap = p["snapshot"] = json.loads(p["snapshot"])
        if (
            p["version"] != len(history) + 1
            or p["sha256"] != _sha(snap)
            or any(snap[k] != p[k] for k in ("job_id", "version", "revision"))
        ):
            raise StoreError("已发布快照摘要或版本异常")
        votes = p["decisions"] = decisions[p["version"]]
        _check_decisions(snap, p["sha256"], votes)
        p["state"] = _decision_state(votes)
        history.append(p)
    # Historical states describe the votes at that version. Current validity is independent.
    current = dict(history[-1]) if history else None
    if current and current["snapshot"]["content_sha256"] != _sha(body):
        current["state"] = "disputed" if opened else "stale"
    state = "disputed" if opened else current["state"] if current else "draft"
    return {
        "job_id": job_id,
        "revision": revision,
        "seq": len(events),
        "ready": ready,
        "state": state,
        "terms": terms,
        "disputes": disputes,
        "current": current,
        "history": history,
        "events": events,
        "limitations": body["limitations"] if body else [],
        "result": body["result"] if body else None,
    }, body


class AcceptanceService:
    def __init__(self, store: FootballStore):
        self.store = store
        self._accounts = _credentials()
        with store._transaction(write=True) as c:
            _schema(c, initialize=True)

    @property
    def ready(self) -> bool:
        return bool(self._accounts)

    def get(self, job_id: str) -> dict:
        with self.store._transaction() as c, _validate():
            _schema(c)
            return _view(c, job_id, self.ready)[0]

    def _authorize(self, action, actor, credential):
        if not self.ready and action == "terms" and not actor and not credential:
            return "DRAFT"
        if (
            self.ready
            and isinstance(credential, str)
            and credential.strip()
            and isinstance(actor, str)
        ):
            given = hashlib.sha256(credential.encode("utf-8")).hexdigest()
            roles = ("A", "B") if action in ("decide", "dispute") else ("ISSUER",)
            for role in roles:
                account, digest = self._accounts[role]
                if hmac.compare_digest(given, digest) and actor == account:
                    return role
        raise AcceptanceDenied("验收身份验证失败或没有此操作权限")

    def _check_parties(self, terms):
        if not terms:
            raise StoreConflict("请先保存合同条款")
        if any(terms[f"party_{r.lower()}"]["id"] != self._accounts[r][0] for r in ("A", "B")):
            raise AcceptanceDenied("合同双方与已配置的验收身份不匹配")

    def _write(self, job_id, action, expected_revision, expected_seq, actor, credential, **data):
        with self.store._transaction(write=True) as c, _validate():
            _schema(c)
            role = self._authorize(action, actor, credential)
            view, body = _view(c, job_id, self.ready)
            revision = view["revision"]
            seq = view["seq"]
            if (
                not revision
                or revision != _integer(expected_revision, 0)
                or seq != _integer(expected_seq, 0)
            ):
                raise StoreConflict("任务未完成或报告及验收记录已变更，请刷新后核对")
            now = _now()
            version = None
            active = view["current"]
            if action == "terms":
                data = _terms(json.loads(_json(data["terms"])))
                if data["video_id"] != _job(c, job_id)["video_id"]:
                    raise StoreError("合同播出编号与任务不匹配")
                if role == "DRAFT":
                    if any(e["role"] != "DRAFT" for e in view["events"]):
                        raise AcceptanceDenied("匿名草稿不能覆盖已认证的验收记录")
                    actor = ""
                else:
                    self._check_parties(data)
                if view["terms"] == data:
                    raise StoreConflict("条款未发生变化")
                if view["state"] == "disputed":
                    raise StoreConflict("有未处置争议，暂不能修改条款")
            else:
                self._check_parties(view["terms"])
            if action == "dispute":
                _field(data["reason"], 2000)
                cid = data["candidate_id"]
                if cid is not None and _field(cid) not in body["report"]["evidence"]:
                    raise StoreNotFound("本播出不存在该候选")
                if any(
                    d["resolution"] is None
                    and d["actor"] == actor
                    and all(d[k] == data[k] for k in data)
                    for d in view["disputes"]
                ):
                    raise StoreConflict("此争议已经登记")
            elif action == "resolve":
                _field(data["reason"], 2000)
                key = _integer(data["dispute_id"])
                dispute = next((d for d in view["disputes"] if d["dispute_id"] == key), None)
                if not dispute:
                    raise StoreNotFound("找不到该争议")
                if dispute["resolution"] is not None:
                    raise StoreConflict("争议已经处置")
                if data["resolution"] not in ("corrected", "dismissed"):
                    raise StoreError("不支持的争议处置方式")
                if data["resolution"] == "corrected" and revision <= dispute["revision"]:
                    raise StoreConflict("更正争议前须先提交较新的报告修订")
            elif action == "publish":
                if view["state"] == "disputed":
                    raise StoreConflict("争议尚未处置")
                content_sha256 = _sha(body)
                if active and active["snapshot"]["content_sha256"] == content_sha256:
                    raise StoreConflict("请先修订报告、处理争议或变更条款，再发布新版")
                version = len(view["history"]) + 1
                snap = {
                    **body,
                    "content_sha256": content_sha256,
                    "version": version,
                    "issuer": actor,
                    "published_at": now,
                }
                _portable(snap)
                encoded = _safe(_json(snap))
                _private_material(encoded, credential, self._accounts)
                data = {"sha256": _sha(snap)}
                c.execute(
                    "INSERT INTO acceptance_publications VALUES(?,?,?,?,?)",
                    (job_id, version, revision, data["sha256"], encoded),
                )
            elif action == "decide":
                version = _integer(data.pop("version"))
                if (
                    view["state"] != "pending"
                    or active["version"] != version
                    or active["revision"] != revision
                    or data["sha256"] != active["sha256"]
                ):
                    raise StoreConflict("请核对当前有效的待确认版本与摘要")
                if any(d["actor"] == actor or d["role"] == role for d in active["decisions"]):
                    raise StoreConflict("该方已提交意见")
                _decision(
                    active["snapshot"],
                    data["sha256"],
                    role,
                    actor,
                    data["decision"],
                    data["reason"],
                    now,
                )
            payload = _safe(_json(data))
            _private_material(payload, credential, self._accounts)
            c.execute(
                "INSERT INTO acceptance_events VALUES(?,?,?,?,?,?,?,?,?)",
                (job_id, seq + 1, revision, action, role, actor, now, payload, version),
            )
            _audit(
                c,
                job_id,
                now,
                "acceptance." + action,
                revision=revision,
                operator=actor or "anonymous",
                reason=data.get("reason", ""),
            )
            return _view(c, job_id, self.ready)[0]

    def save_terms(
        self,
        job_id: str,
        *,
        terms: dict,
        expected_revision: int,
        expected_seq: int,
        actor: str = "",
        credential: str = "",
    ) -> dict:
        return self._write(
            job_id, "terms", expected_revision, expected_seq, actor, credential, terms=terms
        )

    def dispute(
        self,
        job_id: str,
        *,
        reason: str,
        expected_revision: int,
        expected_seq: int,
        actor: str,
        credential: str,
        candidate_id: str | None = None,
    ) -> dict:
        return self._write(
            job_id,
            "dispute",
            expected_revision,
            expected_seq,
            actor,
            credential,
            reason=reason,
            candidate_id=candidate_id,
        )

    def resolve(
        self,
        job_id: str,
        *,
        dispute_id: int,
        resolution: str,
        reason: str,
        expected_revision: int,
        expected_seq: int,
        actor: str,
        credential: str,
    ) -> dict:
        return self._write(
            job_id,
            "resolve",
            expected_revision,
            expected_seq,
            actor,
            credential,
            dispute_id=dispute_id,
            resolution=resolution,
            reason=reason,
        )

    def publish(
        self, job_id: str, *, expected_revision: int, expected_seq: int, actor: str, credential: str
    ) -> dict:
        return self._write(job_id, "publish", expected_revision, expected_seq, actor, credential)

    def decide(
        self,
        job_id: str,
        *,
        version: int,
        sha256: str,
        decision: str,
        expected_revision: int,
        expected_seq: int,
        actor: str,
        credential: str,
        reason: str = "",
    ) -> dict:
        return self._write(
            job_id,
            "decide",
            expected_revision,
            expected_seq,
            actor,
            credential,
            version=version,
            sha256=sha256,
            decision=decision,
            reason=reason,
        )

    def export(self, job_id: str, *, version: int | None = None) -> dict:
        view = self.get(job_id)
        version = len(view["history"]) if version is None else _integer(version)
        if not 1 <= version <= len(view["history"]):
            raise StoreNotFound("没有对应的已发布验收报告")
        item = view["history"][version - 1]
        status = view["state"] if version == len(view["history"]) else "stale"
        result = _bundle(item, view["seq"], status)
        verify_export(result)
        return result

    def verify(self, bundle: dict) -> dict:
        result = verify_export(bundle)
        current = self.get(result["job_id"])
        version = result["version"]
        if version > len(current["history"]) or bundle["seq"] > current["seq"]:
            raise StoreNotFound("本机没有对应的验收记录")
        publication = current["history"][version - 1]
        prefix = current["events"][: bundle["seq"]]
        events = [e for e in prefix if e["version"] == version]
        votes = [e for e in events if e["action"] == "decide"]
        if (
            not events
            or events[0]["action"] != "publish"
            or publication["sha256"] != result["sha256"]
            or _json(publication["decisions"][: len(votes)]) != _json(bundle["decisions"])
        ):
            raise StoreError("导出内容或意见与本机记录不匹配")
        # A job revision can advance without adding an acceptance event. In that
        # case exports before and after the revision have the same event count.
        later = prefix[events[0]["seq"] :]
        actions = {e["action"] for e in later}
        if "publish" in actions:
            possible = {"stale"}
        elif actions & {"terms", "dispute", "resolve"}:
            opened = sum(e["action"] == "dispute" for e in later) > sum(
                e["action"] == "resolve" for e in later
            )
            possible = {"disputed" if opened else "stale"}
        else:
            possible = {_decision_state(bundle["decisions"])}
            if current["revision"] > result["revision"] or current["state"] == "stale":
                possible.add("stale")
        if result["status"] not in possible:
            raise StoreError("导出状态与本机历史不一致")
        live = (
            version == len(current["history"])
            and bundle["seq"] == current["seq"]
            and current["state"] == result["status"]
            and result["status"] not in ("stale", "disputed")
        )
        return {**result, "current": live, "current_status": current["state"]}

"""Read-only local lookup of frozen football acceptance publications."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from itertools import groupby
from operator import itemgetter

from pitchside_api.football_acceptance import (
    _bundle,
    _decision_state,
    _digest_or_none,
    _field,
    _identity,
    _schema,
    _sha,
    _validate,
    _view,
    verify_export,
)
from pitchside_api.football_store import SCHEMA_VERSION, FootballStore, StoreError, _version

_PREFIX = "fba1-"
_SELECTORS = {
    "job_id": "p.job_id",
    "video_id": "j.video_id",
    "contract_id": "json_extract(p.snapshot, '$.terms.contract_id')",
    "sha256": "p.sha256",
}


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise StoreError("请提供完整的发布快照 SHA-256")
    return value.lower()


def acceptance_reference(sha256: str) -> str:
    """Encode the full digest with a transcription check. This grants no access."""
    raw = bytes.fromhex(_digest(sha256))
    check = hashlib.sha256(_PREFIX.encode("ascii") + raw).digest()[:3]
    return _PREFIX + base64.urlsafe_b64encode(raw + check).decode("ascii").rstrip("=")


def _decode(value):
    if type(value) is not str or not re.fullmatch(r"fba1-[A-Za-z0-9_-]{47}", value):
        raise StoreError("验收引用格式无效")
    digest = base64.urlsafe_b64decode(value[len(_PREFIX) :] + "=")[:32].hex()
    if acceptance_reference(digest) != value:
        raise StoreError("验收引用校验失败")
    return digest


def _identifier(value):
    if (
        type(value) is not str
        or not re.fullmatch(r"[\w .()（）#—–-]{1,256}", value)
        or not any(ch.isalnum() for ch in value)
    ):
        raise StoreError("请提供单个有效的业务编号")
    return _field(value)


def _number(value, maximum=(1 << 63) - 1):
    if type(value) is not int or not 1 <= value <= maximum:
        raise StoreError("报告修订、发布版次或查询条数无效")
    return value


def _selector(**options):
    supplied = [(name, value) for name, value in options.items() if value is not None]
    if len(supplied) != 1:
        raise StoreError("请只提供一个合同号、任务号、播出号、发布摘要或验收引用")
    key, value = supplied[0]
    if key == "reference":
        return "sha256", _decode(value)
    return key, _digest(value) if key == "sha256" else _identifier(value)


def _candidates(c, key, value, revision, version, limit):
    # Only static column expressions enter SQL. IDs, filters and limit are bound.
    return c.execute(
        f"""SELECT p.job_id,p.version,j.video_id FROM acceptance_publications p
            JOIN jobs j ON j.id=p.job_id
            WHERE {_SELECTORS[key]} = ? COLLATE BINARY
              AND (? IS NULL OR p.revision=?)
              AND (? IS NULL OR p.version=?)
            ORDER BY j.created_at DESC,p.job_id DESC,p.version DESC LIMIT ?""",
        (value, revision, revision, version, version, limit + 1),
    ).fetchall()


def _publication_seq(view, publication):
    """Bind the frozen terms and publication to their own event prefix."""
    snap = publication["snapshot"]
    events = view["events"]
    related = [event for event in events if event["version"] == publication["version"]]
    published = related[0]
    start = published["seq"] - 1
    terms = events[snap["terms_seq"] - 1]
    if (
        terms["action"] != "terms"
        or terms["seq"] > start
        or terms["payload"] != snap["terms"]
        or any(e["action"] == "terms" for e in events[terms["seq"] : start])
        or published["action"] != "publish"
        or published["role"] != "ISSUER"
        or published["actor"] != snap["issuer"]
        or published["at"] != snap["published_at"]
        or published["revision"] != snap["revision"]
        or published["payload"] != {"sha256": publication["sha256"]}
        or len(related) != 1 + len(publication["decisions"])
        or related != events[start : start + len(related)]
    ):
        raise StoreError("发布记录与验收事件不匹配")
    return published["seq"]


def _package(c, publication, start, seq, current):
    """Report the last matching audit entry without opening or trusting ZIP paths."""
    row = c.execute(
        """SELECT seq,revision,reason FROM audit
           WHERE job_id=? AND action='exported'
             AND json_extract(reason,'$.acceptance_version')=?
           ORDER BY seq DESC LIMIT 1""",
        (publication["job_id"], publication["version"]),
    ).fetchone()
    if not row:
        return None
    entry = json.loads(row["reason"])
    exported = _number(entry["acceptance_seq"])
    # A publication can be pending both before and after one vote. The export
    # must belong to the correct prefix of the append-only acceptance events.
    recorded = c.execute(
        """SELECT count(*) FROM audit WHERE job_id=? AND seq<? AND action IN
           ('acceptance.terms','acceptance.publish','acceptance.decide',
            'acceptance.dispute','acceptance.resolve')""",
        (publication["job_id"], row["seq"]),
    ).fetchone()[0]
    votes = publication["decisions"]
    if (
        exported != recorded
        or not start <= exported <= start + len(votes)
        or _number(entry["revision"]) != row["revision"]
        or row["revision"] != publication["revision"]
        or _number(entry["acceptance_version"]) != publication["version"]
        or entry["acceptance_status"] != _decision_state(votes[: exported - start])
        or not _digest_or_none(entry["archive_sha256"])
        or not _digest_or_none(entry["manifest_sha256"])
        or entry["sha256"] != entry["archive_sha256"]
    ):
        raise StoreError("报告包登记与发布记录不一致")
    return {
        "revision": row["revision"],
        "acceptance_version": publication["version"],
        "acceptance_seq": exported,
        "acceptance_status": entry["acceptance_status"],
        "archive_sha256": entry["archive_sha256"],
        "manifest_sha256": entry["manifest_sha256"],
        "current": current and exported == seq,
    }


def _item(c, view, row):
    version = _number(row["version"])
    publication = view["history"][version - 1]
    snap = publication["snapshot"]
    status = view["state"] if version == len(view["history"]) else "stale"
    current = status not in ("stale", "disputed")
    verify_export(_bundle(publication, view["seq"], status))
    start = _publication_seq(view, publication)
    report = c.execute(
        "SELECT report FROM reports WHERE job_id=? AND revision=?",
        (row["job_id"], publication["revision"]),
    ).fetchone()
    if (
        snap["terms"]["video_id"] != row["video_id"]
        or not report
        or snap["report_sha256"] != _sha(json.loads(report["report"]))
    ):
        raise StoreError("验收记录与播出或报告不一致")

    terms = snap["terms"]
    ids = {
        "job_id": _identifier(row["job_id"]),
        "video_id": _identifier(row["video_id"]),
        "contract_id": _identifier(terms["contract_id"]),
    }
    identities = {snap["issuer"], *terms["party_a"].values(), *terms["party_b"].values()}
    if set(map(_identity, ids.values())).intersection(map(_identity, identities)):
        raise StoreError("业务编号与验收身份重合")
    decisions = {d["role"]: d["decision"] for d in publication["decisions"]}
    return {
        **ids,
        "revision": publication["revision"],
        "version": version,
        "sha256": publication["sha256"],
        "reference": acceptance_reference(publication["sha256"]),
        "status": status,
        "current": current,
        "current_status": view["state"],
        "decision_state": publication["state"],
        "party_a": decisions.get("A", "pending"),
        "party_b": decisions.get("B", "pending"),
        "package": _package(c, publication, start, view["seq"], current),
    }


def trace_acceptance(
    store: FootballStore,
    *,
    contract_id: str | None = None,
    job_id: str | None = None,
    video_id: str | None = None,
    sha256: str | None = None,
    reference: str | None = None,
    revision: int | None = None,
    version: int | None = None,
    limit: int = 10,
) -> dict:
    """Look up one exact identifier within a single, bounded local read transaction."""
    key, value = _selector(
        contract_id=contract_id,
        job_id=job_id,
        video_id=video_id,
        sha256=sha256,
        reference=reference,
    )
    _number(limit, 50)
    for number in (revision, version):
        if number is not None:
            _number(number)
    # FootballStore._transaction opens in create mode even on reads. Never
    # recreate a missing store or initialize a missing acceptance extension here.
    try:
        uri = store.path.as_uri() + "?mode=ro"
        with (
            closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=10)) as c,
            _validate(),
        ):
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA trusted_schema=OFF")
            c.execute("PRAGMA query_only=ON")
            c.execute("BEGIN")
            if _version(c) != SCHEMA_VERSION:
                raise StoreError("业务库版本已改变")
            _schema(c)
            rows = _candidates(c, key, value, revision, version, limit)
            items = []
            for selected, matches in groupby(rows[:limit], itemgetter("job_id")):
                view, _ = _view(c, selected, False)
                for row in matches:
                    item = _item(c, view, row)
                    if item[key] != value:
                        raise StoreError("查询结果与发布记录不匹配")
                    items.append(item)
            return {"items": items, "truncated": len(rows) > limit}
    except (OSError, sqlite3.Error, ArithmeticError, StoreError):
        raise StoreError("无法读取或核对本机验收记录，请检查业务库和发布历史") from None

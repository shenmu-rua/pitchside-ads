"""本机足球任务与复核历史。路径由 API 服务传入，库中不存放取流地址。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from pitchside_ads.common.errors import FileFormatError, PitchsideError
from pitchside_ads.common.fileio import read_json, write_json

_APP_ID = 0x4F445046  # 固定的数据库应用编号，防止误把单图历史库当成业务库升级
SCHEMA_VERSION = 2
_STATUSES = ("queued", "running", "finished", "cancelled", "failed")
_SOURCE_KINDS = ("image", "file", "video", "stream", "camera")
_MIGRATIONS = {
    1: (
        "CREATE TABLE matches (id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL)",
        """CREATE TABLE broadcasts (
            id TEXT NOT NULL PRIMARY KEY, match_id TEXT NOT NULL REFERENCES matches(id),
            source_kind TEXT NOT NULL)""",
        "CREATE TABLE brands (id TEXT NOT NULL PRIMARY KEY)",
        """CREATE TABLE jobs (
            id TEXT NOT NULL PRIMARY KEY, video_id TEXT NOT NULL REFERENCES broadcasts(id),
            title TEXT NOT NULL, config TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT,
            processed_frames INTEGER NOT NULL DEFAULT 0 CHECK(processed_frames >= 0),
            processed_ms INTEGER NOT NULL DEFAULT 0 CHECK(processed_ms >= 0),
            status TEXT NOT NULL CHECK(status IN ('queued','running','finished','cancelled','failed')),
            revision INTEGER CHECK(revision > 0),
            CHECK((status='finished') = (revision IS NOT NULL)),
            FOREIGN KEY (id, revision) REFERENCES reports(job_id, revision))""",
        """CREATE TABLE originals (
            job_id TEXT NOT NULL PRIMARY KEY REFERENCES jobs(id), observations TEXT NOT NULL)""",
        """CREATE TABLE reports (
            job_id TEXT NOT NULL REFERENCES jobs(id), revision INTEGER NOT NULL,
            report TEXT NOT NULL, PRIMARY KEY(job_id, revision))""",
        """CREATE TABLE evidence (
            job_id TEXT NOT NULL REFERENCES jobs(id), candidate_id TEXT NOT NULL,
            start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, evidence_ref TEXT NOT NULL,
            brand_id TEXT REFERENCES brands(id), PRIMARY KEY(job_id,candidate_id),
            CHECK(0 <= start_ms AND start_ms < end_ms))""",
        """CREATE TABLE rates (
            job_id TEXT NOT NULL, revision INTEGER NOT NULL, start_ms INTEGER NOT NULL,
            end_ms INTEGER NOT NULL, price TEXT NOT NULL, reference_ms INTEGER NOT NULL,
            currency TEXT NOT NULL, source TEXT NOT NULL, scenario INTEGER NOT NULL,
            PRIMARY KEY(job_id,revision,start_ms),
            FOREIGN KEY(job_id,revision) REFERENCES reports(job_id,revision),
            CHECK(0 <= start_ms AND start_ms < end_ms AND reference_ms > 0 AND scenario IN (0,1)))""",
        """CREATE TABLE intervals (
            job_id TEXT NOT NULL, revision INTEGER NOT NULL, brand_id TEXT NOT NULL REFERENCES brands(id),
            start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, cut_id TEXT NOT NULL,
            equivalent_ms REAL NOT NULL, PRIMARY KEY(job_id,revision,brand_id,start_ms),
            FOREIGN KEY(job_id,revision) REFERENCES reports(job_id,revision),
            CHECK(0 <= start_ms AND start_ms < end_ms AND equivalent_ms BETWEEN 0 AND end_ms - start_ms))""",
        """CREATE TABLE interval_evidence (
            job_id TEXT NOT NULL, revision INTEGER NOT NULL, brand_id TEXT NOT NULL,
            start_ms INTEGER NOT NULL, candidate_id TEXT NOT NULL,
            PRIMARY KEY(job_id,revision,brand_id,start_ms,candidate_id),
            FOREIGN KEY(job_id,revision,brand_id,start_ms) REFERENCES intervals(job_id,revision,brand_id,start_ms),
            FOREIGN KEY(job_id,candidate_id) REFERENCES evidence(job_id,candidate_id))""",
        """CREATE TABLE reviews (
            job_id TEXT NOT NULL, revision INTEGER NOT NULL, idx INTEGER NOT NULL,
            candidate_id TEXT NOT NULL, start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
            operator TEXT NOT NULL, reason TEXT NOT NULL, before_value TEXT NOT NULL, after_value TEXT NOT NULL,
            PRIMARY KEY(job_id,revision,idx), CHECK(0 <= start_ms AND start_ms < end_ms),
            FOREIGN KEY(job_id,revision) REFERENCES reports(job_id,revision),
            FOREIGN KEY(job_id,candidate_id) REFERENCES evidence(job_id,candidate_id))""",
        """CREATE TABLE audit (
            seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id), at TEXT NOT NULL,
            action TEXT NOT NULL, revision INTEGER, operator TEXT NOT NULL, reason TEXT NOT NULL,
            FOREIGN KEY(job_id,revision) REFERENCES reports(job_id,revision))""",
    ),
    2: (
        "ALTER TABLE jobs ADD COLUMN progress_ratio REAL CHECK(progress_ratio BETWEEN 0 AND 1)",
        "UPDATE jobs SET progress_ratio=1 WHERE status='finished'",
        "CREATE INDEX jobs_time ON jobs(created_at DESC, id DESC)",
        "CREATE INDEX jobs_status_time ON jobs(status, created_at DESC, id DESC)",
        "CREATE INDEX jobs_video ON jobs(video_id)",
        "CREATE INDEX broadcasts_match ON broadcasts(match_id)",
        "CREATE INDEX intervals_brand ON intervals(brand_id, job_id, revision, start_ms)",
        "CREATE INDEX reviews_candidate ON reviews(job_id, candidate_id)",
        "CREATE INDEX links_candidate ON interval_evidence(job_id, candidate_id)",
        "CREATE INDEX audit_job ON audit(job_id, seq)",
    ),
}

_SELECT = """SELECT j.id, j.video_id, j.title, b.source_kind, b.match_id, m.name AS match_name,
    j.status, j.created_at, j.updated_at, j.error, j.processed_frames, j.processed_ms, j.progress_ratio,
    COALESCE(j.revision, 0) AS revision, j.summary
    FROM jobs j JOIN broadcasts b ON j.video_id=b.id JOIN matches m ON m.id=b.match_id"""


class StoreError(PitchsideError):
    """存储路径、数据或结构有误。"""


class StoreConflict(StoreError):
    """任务状态或报告版本已改变。"""


class StoreNotFound(StoreError):
    """没有此任务。"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


_SENSITIVE = (
    "password",
    "passwd",
    "passphrase",
    "pwd",
    "secret",
    "token",
    "key",
    "cookie",
    "auth",
    "authorization",
    "credential",
    "credentials",
    "header",
    "headers",
    "url",
    "uri",
    "sessionid",
)
_PRIVATE = re.compile(
    r"""(?:rtsp[s]?|rtmp[s]?|srt|udp|https?)\s*:|bearer\s+\S|-----begin [a-z ]*private key"""
    r"|(?:" + "|".join(_SENSITIVE) + r""")["'\\\s]*[:=]"""
)


def _safe(value: str) -> str:
    decoded = unquote(unquote(value)).casefold()
    # 长报告通常只有帧和时间记录，先用字符串搜索跳过没有可疑内容的整段 JSON。
    markers = (*_SENSITIVE, "rtsp", "rtmp", "srt", "udp", "http", "bearer")
    if "://" in decoded or (
        (len(decoded) < 256 or any(m in decoded for m in markers)) and _PRIVATE.search(decoded)
    ):
        raise StoreError("业务库不能保存流地址或凭据")
    return value


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StoreError("必填文本不能为空")
    return _safe(value)


def _json(value) -> str:
    try:
        return _safe(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        raise StoreError("请传入有效 JSON 数据") from None


def _object(value) -> str:
    if value is not None and not isinstance(value, dict):
        raise StoreError("配置、报告和摘要应为 JSON 对象")
    return _json({} if value is None else value)


def _version(conn: sqlite3.Connection, *, fresh=False) -> int:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    app_id = conn.execute("PRAGMA application_id").fetchone()[0]
    if (
        fresh
        and version == app_id == 0
        and not conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    ):
        return 0
    if app_id != _APP_ID or not 1 <= version <= SCHEMA_VERSION:
        raise StoreError("数据库标识或结构版本不兼容，拒绝覆盖或降级")
    return version


def _row(record) -> dict:
    if record is None:
        raise StoreNotFound("找不到足球分析任务")
    data = dict(record)
    data["summary"] = json.loads(data["summary"])
    return data


def _job(conn, job_id):
    return _row(conn.execute(_SELECT + " WHERE j.id=?", (_text(job_id),)).fetchone())


def _audit(conn, job_id, at, action, *, revision=None, operator="system", reason=""):
    conn.execute(
        "INSERT INTO audit(job_id, at, action, revision, operator, reason) VALUES (?,?,?,?,?,?)",
        (job_id, at, action, revision, operator, reason),
    )


def _span(item, last=0):
    a, b = item["start_ms"], item["end_ms"]
    if type(a) is not int or type(b) is not int or not last <= a < b:
        raise StoreError("报告中的时间边界无效或发生重叠")
    return a, b


def _linked_candidates(interval, evidence):
    """每段必须由同播出、同镜头、覆盖此段的原始候选支撑。"""
    cursor = interval["start_ms"]
    linked = set()
    for segment in interval["segments"]:
        start, end = _span(segment, cursor)
        ids = segment["candidate_ids"]
        if start != cursor or not isinstance(ids, list) or segment["candidate_id"] not in ids:
            raise StoreError("曝光区间分段或主证据不一致")
        for cid in ids:
            item = evidence[cid]
            if (
                not item["start_ms"] <= start < end <= item["end_ms"]
                or item.get("cut_id", interval["cut_id"]) != interval["cut_id"]
            ):
                raise StoreError("候选时间或镜头与曝光区间不一致")
            linked.add(cid)
        cursor = end
    if cursor != interval["end_ms"]:
        raise StoreError("曝光区间缺少完整分段")
    return linked


def _index(conn, job_id, revision, report):
    """保存外键可追溯的查询列，完整业务字段由报告快照保留。"""
    evidence, brands = report["evidence"], report["brands"]
    if not isinstance(evidence, dict) or not isinstance(brands, list):
        raise StoreError("证据或品牌列表格式有误")
    names = {_text(b["brand_id"]) for b in brands}
    names.update(_text(e["brand_id"]) for e in evidence.values() if e.get("brand_id") is not None)
    conn.executemany("INSERT OR IGNORE INTO brands VALUES(?)", ((name,) for name in names))
    if revision == 1:
        conn.executemany(
            "INSERT INTO evidence VALUES(?,?,?,?,?,?)",
            (
                (job_id, _text(cid), *_span(e), _text(e["evidence_ref"]), e.get("brand_id"))
                for cid, e in evidence.items()
            ),
        )
    key = (job_id, revision)
    end = 0
    for rate in report.get("rates", []):
        start, end = _span(rate, end)
        conn.execute(
            "INSERT INTO rates VALUES(?,?,?,?,?,?,?,?,?)",
            (
                *key,
                start,
                end,
                rate["price"],
                rate["reference_ms"],
                rate["currency"],
                rate["source"],
                rate["scenario"],
            ),
        )
    for brand in brands:
        end = 0
        for interval in brand["intervals"]:
            start, end = _span(interval, end)
            prefix = (*key, brand["brand_id"], start)
            conn.execute(
                "INSERT INTO intervals VALUES(?,?,?,?,?,?,?)",
                (*prefix, end, _text(interval["cut_id"]), interval["equivalent_ms"]),
            )
            candidates = _linked_candidates(interval, evidence)
            conn.executemany(
                "INSERT INTO interval_evidence VALUES(?,?,?,?,?)",
                ((*prefix, _text(cid)) for cid in candidates),
            )
    for i, review in enumerate(report.get("reviews", [])):
        cid = _text(review["candidate_id"])
        start, end = _span(review)
        original = evidence[cid]
        if not original["start_ms"] <= start < end <= original["end_ms"]:
            raise StoreError("复核超出候选区间")
        conn.execute(
            "INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                *key,
                i,
                cid,
                start,
                end,
                _text(review["operator"]),
                _text(review["reason"]),
                _object(review["before"]),
                _object(review["after"]),
            ),
        )


class FootballStore:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction(write=True, migrate=True) as conn:
            current = _version(conn, fresh=True)
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in _MIGRATIONS[version]:
                    conn.execute(statement)
                conn.execute(f"PRAGMA application_id={_APP_ID}")
                conn.execute(f"PRAGMA user_version={version}")
            required = {
                "matches",
                "broadcasts",
                "brands",
                "jobs",
                "originals",
                "reports",
                "evidence",
                "rates",
                "intervals",
                "interval_evidence",
                "reviews",
                "audit",
            }
            tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not required <= tables:
                raise StoreError("足球业务库缺少必要的数据表")
            conn.execute(_SELECT + " LIMIT 0")

    @contextmanager
    def _transaction(self, *, write=False, migrate=False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys=ON")
                conn.execute("PRAGMA trusted_schema=OFF")
                with conn:
                    conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    if not migrate and _version(conn) != SCHEMA_VERSION:
                        raise StoreError("数据库版本已改变，请重新打开")
                    yield conn
                if migrate:
                    conn.execute("PRAGMA journal_mode=WAL")
        except (OverflowError, UnicodeError):
            raise StoreError("字段超出数据库数值或文本的可存储范围") from None
        except sqlite3.IntegrityError:
            raise StoreError("业务数据违反唯一性、时间范围或证据关联约束") from None
        except sqlite3.DatabaseError:
            raise StoreError("足球业务库访问失败，请检查文件、结构版本与写锁") from None

    @property
    def version(self) -> int:
        with self._transaction() as conn:
            return _version(conn)

    def create(
        self,
        job_id: str,
        *,
        match_id: str,
        match_name: str,
        video_id: str,
        source_kind: str,
        title: str,
        config: dict | None = None,
    ) -> dict:
        for value in (job_id, match_id, match_name, video_id, title):
            _text(value)
        if source_kind not in _SOURCE_KINDS:
            raise StoreError("来源类型无效")
        options = _object(config)
        with self._transaction(write=True) as c:
            if c.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
                raise StoreConflict("任务编号已存在")
            c.execute("INSERT OR IGNORE INTO matches VALUES(?,?)", (match_id, match_name))
            c.execute(
                "INSERT OR IGNORE INTO broadcasts VALUES(?,?,?)", (video_id, match_id, source_kind)
            )
            if not c.execute(
                """SELECT 1 FROM broadcasts b JOIN matches m ON b.match_id=m.id
                WHERE b.id=? AND b.source_kind=? AND m.id=? AND m.name=?""",
                (video_id, source_kind, match_id, match_name),
            ).fetchone():
                raise StoreConflict("同一比赛或播出编号的元数据不一致")
            now = _now()
            c.execute(
                """INSERT INTO jobs(id,video_id,title,config,created_at,updated_at,status)
                VALUES(?,?,?,?,?,?,'queued')""",
                (job_id, video_id, title, options, now, now),
            )
            _audit(c, job_id, now, "queued")
            return _job(c, job_id)

    def _transition(self, job_id, target, error=None):
        with self._transaction(write=True) as c:
            old = _job(c, job_id)["status"]
            if old == target == "cancelled":
                return _job(c, job_id)
            if old != "queued" and not (old == "running" and target in ("cancelled", "failed")):
                raise StoreConflict("任务状态已改变，请刷新")
            now = _now()
            c.execute(
                "UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?",
                (target, error, now, job_id),
            )
            _audit(c, job_id, now, target, reason=error or "")
            return _job(c, job_id)

    def start(self, job_id: str) -> dict:
        return self._transition(job_id, "running")

    def cancel(self, job_id: str) -> dict:
        return self._transition(job_id, "cancelled")

    def fail(self, job_id: str, error: str) -> dict:
        try:
            message = _text(error)
        except StoreError:
            message = "任务失败，敏感或空白详情已省略"
        return self._transition(job_id, "failed", message)

    def recover(self) -> int:
        """单进程服务启动时调用一次，不在普通打开数据库时抢占正在运行的任务。"""
        with self._transaction(write=True) as c:
            now, reason = _now(), "服务重启，未完成任务已中止"
            jobs = c.execute("SELECT id FROM jobs WHERE status IN ('queued','running')").fetchall()
            c.execute(
                "UPDATE jobs SET status='failed',error=?,updated_at=? WHERE status IN ('queued','running')",
                (reason, now),
            )
            for row in jobs:
                _audit(c, row["id"], now, "recovered", reason=reason)
            return len(jobs)

    def progress(
        self,
        job_id: str,
        *,
        processed_frames: int,
        processed_ms: int,
        progress_ratio: float | None = None,
    ) -> dict:
        if any(type(n) is not int or n < 0 for n in (processed_frames, processed_ms)):
            raise StoreError("进度须为非负整数")
        if progress_ratio is not None and (
            type(progress_ratio) not in (int, float) or not 0 <= progress_ratio <= 1
        ):
            raise StoreError("进度比例须在 0 至 1 范围内")
        with self._transaction(write=True) as c:
            row = _job(c, job_id)
            if (
                row["status"] != "running"
                or processed_frames < row["processed_frames"]
                or processed_ms < row["processed_ms"]
                or (progress_ratio is not None and progress_ratio < (row["progress_ratio"] or 0))
            ):
                raise StoreConflict("任务已停止或进度回退")
            c.execute(
                """UPDATE jobs SET processed_frames=?,processed_ms=?,
                progress_ratio=coalesce(?,progress_ratio),updated_at=? WHERE id=?""",
                (processed_frames, processed_ms, progress_ratio, _now(), job_id),
            )
            return _job(c, job_id)

    def finish(
        self,
        job_id: str,
        report: dict,
        *,
        observations: Iterable[dict] = (),
        summary: dict | None = None,
    ) -> dict:
        rows = list(observations)
        if not all(isinstance(row, dict) for row in rows):
            raise StoreError("原始观察应为 JSON 对象序列")
        return self._publish(job_id, 0, report, summary, "system", "初次报告", _json(rows))

    def revise(
        self,
        job_id: str,
        expected_revision: int,
        report: dict,
        *,
        operator: str,
        reason: str,
        summary: dict | None = None,
        expected_seq: int | None = None,
    ) -> dict:
        if type(expected_revision) is not int or expected_revision < 1:
            raise StoreError("复核须提供有效报告版本")
        return self._publish(
            job_id,
            expected_revision,
            report,
            summary,
            _text(operator),
            _text(reason),
            None,
            expected_seq=expected_seq,
        )

    def _publish(
        self,
        job_id,
        expected,
        report,
        summary,
        operator,
        reason,
        observations,
        *,
        expected_seq=None,
    ):
        if not isinstance(report, dict):
            raise StoreError("需要完整的曝光报告")
        body, brief = _object(report), _object(summary)
        # 使用已验证的快照建索引，避免调用方随后修改字典导致快照与关联行不一致。
        snapshot = json.loads(body)
        with self._transaction(write=True) as c:
            row = _job(c, job_id)
            if (
                row["status"] != ("finished" if expected else "running")
                or row["revision"] != expected
            ):
                raise StoreConflict("任务状态或报告版本已改变，请刷新后重算")
            if expected_seq is not None:
                # BEGIN IMMEDIATE 已取得写锁。预览与提交之间也可能只变更了签认事件。
                if type(expected_seq) is not int or expected_seq < 0:
                    raise StoreError("须提供有效的验收事件序号")
                if not c.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='acceptance_events'"
                ).fetchone():
                    raise StoreConflict("未初始化验收事件表")
                seen = c.execute(
                    "SELECT coalesce(max(seq),0),count(*) FROM acceptance_events WHERE job_id=?",
                    (job_id,),
                ).fetchone()
                if seen[0] != expected_seq or seen[1] != expected_seq:
                    raise StoreConflict("签认已改变，请重新核对修订")
            if row["video_id"] != snapshot.get("video_id"):
                raise StoreError("报告与播出编号不匹配")
            if expected:
                original = c.execute(
                    "SELECT report FROM reports WHERE job_id=? AND revision=1", (job_id,)
                ).fetchone()
                if json.loads(original[0])["evidence"] != snapshot.get("evidence"):
                    raise StoreConflict("复核不能替换原始证据")
            else:
                c.execute("INSERT INTO originals VALUES(?,?)", (job_id, observations))
            revision = expected + 1
            c.execute("INSERT INTO reports VALUES(?,?,?)", (job_id, revision, body))
            try:
                _index(c, job_id, revision, snapshot)
            except (TypeError, KeyError, AttributeError, OverflowError):
                raise StoreError("曝光报告缺少字段或关联不正确") from None
            now = _now()
            c.execute(
                """UPDATE jobs SET status='finished',revision=?,summary=?,updated_at=?,progress_ratio=1
                WHERE id=?""",
                (revision, brief, now, job_id),
            )
            _audit(
                c,
                job_id,
                now,
                "revised" if expected else "finished",
                revision=revision,
                operator=operator,
                reason=reason,
            )
            return _job(c, job_id)

    def get(self, job_id: str, *, detail: bool = False) -> dict:
        with self._transaction() as c:
            row = _job(c, job_id)
            if detail:
                row["config"] = json.loads(
                    c.execute("SELECT config FROM jobs WHERE id=?", (job_id,)).fetchone()[0]
                )
                row["audit"] = [
                    dict(a)
                    for a in c.execute("SELECT * FROM audit WHERE job_id=? ORDER BY seq", (job_id,))
                ]
                row.update(report=None, original_report=None, observations=[])
                if row["revision"]:
                    rows = c.execute(
                        "SELECT observations FROM originals WHERE job_id=?", (job_id,)
                    ).fetchone()
                    row["observations"] = json.loads(rows[0])
                    for record in c.execute(
                        "SELECT revision,report FROM reports WHERE job_id=? AND revision IN (1,?)",
                        (job_id, row["revision"]),
                    ):
                        if record["revision"] == 1:
                            row["original_report"] = json.loads(record["report"])
                        if record["revision"] == row["revision"]:
                            row["report"] = json.loads(record["report"])
            return row

    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> tuple[int, list[dict]]:
        if type(limit) is not int or limit <= 0 or type(offset) is not int or offset < 0:
            raise StoreError("分页参数应为正整数条数和非负整数偏移")
        if status is not None and status not in _STATUSES:
            raise StoreError("任务状态无效")
        where, args = (" WHERE j.status=?", (status,)) if status else ("", ())
        with self._transaction() as c:
            total = c.execute("SELECT COUNT(*) FROM jobs j" + where, args).fetchone()[0]
            rows = c.execute(
                _SELECT + where + " ORDER BY j.created_at DESC,j.id DESC LIMIT ? OFFSET ?",
                (*args, limit, offset),
            )
            return total, [_row(r) for r in rows]

    def backup(self, target: Path) -> Path:
        """生成独立快照。清单是完成标志，已有目录一律拒绝写入。"""
        target = Path(target)
        if target.exists() or target.is_symlink():
            raise StoreConflict("备份目标必须为新目录")
        try:
            target.mkdir(parents=True)
            snapshot = target / "football.db"
            with self._transaction() as src, closing(sqlite3.connect(snapshot)) as dst:
                src.backup(dst)
            version = _seal(snapshot)
            write_json(
                target / "manifest.json",
                {"format": 1, "version": version, "sha256": _sha(snapshot), "at": _now()},
            )
            return target
        except (OSError, sqlite3.DatabaseError):
            raise StoreError("生成足球业务库备份失败") from None

    @classmethod
    def restore(cls, source: Path, target: Path) -> FootballStore:
        """校验副本，迁移在临时目录中完成，只发布到全新文件。"""
        source, target = Path(source).resolve(), Path(target)
        if target.resolve().is_relative_to(source) or _occupied(target):
            raise StoreConflict("只允许恢复到备份目录以外的新数据库文件")
        try:
            manifest, snapshot = source / "manifest.json", source / "football.db"
            if (
                not manifest.is_file()
                or not snapshot.is_file()
                or manifest.is_symlink()
                or snapshot.is_symlink()
            ):
                raise StoreError("备份快照或清单无效")
            info = read_json(manifest)
            if not isinstance(info, dict) or info.get("format") != 1:
                raise StoreError("备份格式无效")
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as stage:
                db = Path(stage) / "restore.db"
                shutil.copyfile(snapshot, db)
                if _sha(db) != info.get("sha256") or _seal(db) != info.get("version"):
                    raise StoreError("备份内容与清单不一致")
                cls(db)
                _seal(db)
                if _occupied(target):
                    raise StoreConflict("恢复目标已被占用")
                # 同文件系统发布，目标若在此刻被创建，link 失败且不会覆盖它。
                os.link(db, target)
            return cls(target)
        except (OSError, sqlite3.DatabaseError, FileFormatError, UnicodeError):
            raise StoreError("恢复失败，请检查备份及目标目录") from None


def _occupied(target):
    paths = [target.with_name(target.name + suffix) for suffix in ("", "-wal", "-shm", "-journal")]
    return any(p.exists() or p.is_symlink() for p in paths)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _seal(db):
    """独立文件必须包含 WAL 中的全部内容，并通过结构与外键核验。"""
    with closing(sqlite3.connect(db)) as c:
        c.execute("PRAGMA trusted_schema=OFF")
        version = _version(c)
        c.execute("PRAGMA journal_mode=DELETE")
        if (
            c.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or c.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise StoreError("数据库完整性或外键核验失败")
        return version

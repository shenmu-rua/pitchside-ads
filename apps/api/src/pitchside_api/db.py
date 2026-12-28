"""Web 端的数据库 var/api/app.db（D9-web 第 8 节、FR-W13）。

用标准库 sqlite3：一台服务器、几个人同时用，SQLite 足够，也不用另装数据库。数据库属于应用私有运行数据，
放在受保护的 var/ 区域（D9-4）：pitchside reset 不碰它。

表结构有版本号（SQLite 的 user_version）：每次改表结构，在 MIGRATIONS 里加一段 SQL、把 SCHEMA_VERSION 加一，
打开数据库时按顺序补上没做过的迁移。数据库比程序新（别人用新版本建的）时拒绝打开，不悄悄改表。
每次操作开一个连接：接口在线程池里处理，批量任务在后台线程里，各用各的连接，互不干扰。
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.paths import area_dir

logger = logging.getLogger(__name__)
DB_FILE = "app.db"
JSON_COLUMNS = ("thresholds", "detections", "display_names")


class DatabaseError(PitchsideError):
    """数据库打不开：比程序新，或者文件损坏。"""


def api_dir() -> Path:
    """Web 端的数据目录：<工作区>/var/api。"""
    return area_dir("var") / "api"


# 第一版：历史记录、批量任务（及其中的每张图）、设置
_V1 = """
        CREATE TABLE records (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,          -- 本地时间，ISO 8601，带时区，例如 2026-12-14T15:03:21+08:00
            batch_id TEXT,                     -- 属于哪个批量任务；单图检测为空
            filename TEXT NOT NULL,            -- 上传时的名字：只用于显示，不用来存文件
            original_path TEXT NOT NULL,       -- 相对 var/api/ 的路径，文件名由程序生成
            rendered_path TEXT NOT NULL,
            model_ref TEXT NOT NULL,           -- 检测当时的模型、后端、阈值、告警类别（FR-W7）
            model_name TEXT NOT NULL,
            backend TEXT NOT NULL,
            thresholds TEXT NOT NULL,          -- JSON
            alarm_class TEXT NOT NULL,
            detections TEXT NOT NULL,          -- JSON：[{cls, display_name, score, box}]
            display_names TEXT NOT NULL,       -- JSON：检测当时每个类别的显示名（与画在图上的一致）
            violation INTEGER NOT NULL,        -- 0 或 1
            width INTEGER NOT NULL,
            height INTEGER NOT NULL
        );
        CREATE INDEX records_created ON records (created_at);
        CREATE INDEX records_model ON records (model_ref, created_at);
        CREATE INDEX records_batch ON records (batch_id);
        CREATE TABLE batches (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            total INTEGER NOT NULL,
            done INTEGER NOT NULL DEFAULT 0,   -- 已处理的张数（含失败）
            failed INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL               -- queued、running、finished、failed
        );
        CREATE TABLE batch_items (             -- 批量任务里的每张图：失败的图没有历史记录，失败原因记在这里
            batch_id TEXT NOT NULL REFERENCES batches (id),
            idx INTEGER NOT NULL,
            filename TEXT NOT NULL,
            status TEXT NOT NULL,              -- pending、done、failed
            record_id TEXT,
            error TEXT,
            PRIMARY KEY (batch_id, idx)
        );
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

SCHEMA_VERSION = 1
MIGRATIONS: dict[int, str] = {
    1: _V1
}  # 目标版本 → 迁移的 SQL；一个迁移和版本号一起提交，要么全做，要么全不做


class Database:
    """一个 SQLite 数据库文件。创建时补上没做过的迁移。

    Raises:
        DatabaseError: 数据库比程序新，或者不是数据库文件。
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._migrate()
        except sqlite3.DatabaseError as exc:
            raise DatabaseError(
                f"数据库 {self.path.name} 打不开：{exc}",
                hint=f"文件可能损坏；先把 {self.path} 挪到别处保存，再启动会新建一个空的数据库",
            ) from exc

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """一次操作：成功时提交，出错时回滚。"""
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @property
    def version(self) -> int:
        """表结构的版本。"""
        with self.connect() as conn:
            return conn.execute("PRAGMA user_version").fetchone()[0]

    def _migrate(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")  # 写的时候别人照常能读
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            if current > SCHEMA_VERSION:
                raise DatabaseError(
                    f"数据库 {self.path.name} 的结构版本是 {current}，这个版本的 pitchside-api 只认识到 {SCHEMA_VERSION}",
                    hint="升级 pitchside-api；不要用旧版本打开新版本建的数据库",
                )
            for target in range(current + 1, SCHEMA_VERSION + 1):
                logger.info("数据库结构：版本 %d → %d", target - 1, target)
                conn.executescript(
                    f"BEGIN;\n{MIGRATIONS[target]}\nPRAGMA user_version = {target};\nCOMMIT;"
                )

    # ------------------------------------------------------------ 设置
    def get_setting(self, key: str) -> str | None:
        """一项设置；没有时为 None。"""
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        """保存一项设置。"""
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ------------------------------------------------------------ 历史记录
    RECORD_COLUMNS = (
        "id", "created_at", "batch_id", "filename", "original_path", "rendered_path", "model_ref",
        "model_name", "backend", "thresholds", "alarm_class", "detections", "display_names", "violation",
        "width", "height",
    )  # fmt: skip

    def insert_record(self, row: dict[str, Any], *, item: int | None = None) -> None:
        """写一条历史记录。thresholds、detections 存成 JSON。

        属于批量任务时（item 是图在任务里的序号），同一个事务里把这张图标为完成、进度加一：
        不会出现“记录写了、进度没走”的半截状态。
        """
        values = [
            json.dumps(row[c], ensure_ascii=False) if c in JSON_COLUMNS else row[c]
            for c in self.RECORD_COLUMNS
        ]
        with self.connect() as conn:
            conn.execute(
                f"INSERT INTO records ({', '.join(self.RECORD_COLUMNS)}) "
                f"VALUES ({', '.join('?' * len(self.RECORD_COLUMNS))})",
                values,
            )
            if item is not None:
                conn.execute(
                    "UPDATE batch_items SET status = 'done', record_id = ? WHERE batch_id = ? AND idx = ?",
                    (row["id"], row["batch_id"], item),
                )
                conn.execute("UPDATE batches SET done = done + 1 WHERE id = ?", (row["batch_id"],))

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        """一条历史记录；没有时为 None。"""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ 批量任务
    def create_batch(
        self, batch_id: str, created_at: str, items: list[tuple[str, str | None]]
    ) -> None:
        """新建批量任务。items 是每张图的（显示名，收下时就发现的问题）；有问题的图直接记为失败。"""
        failed = sum(1 for _, error in items if error)
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO batches (id, created_at, total, done, failed, status) VALUES (?, ?, ?, ?, ?, 'queued')",
                (batch_id, created_at, len(items), failed, failed),
            )
            conn.executemany(
                "INSERT INTO batch_items (batch_id, idx, filename, status, error) VALUES (?, ?, ?, ?, ?)",
                [
                    (batch_id, i, name, "failed" if error else "pending", error)
                    for i, (name, error) in enumerate(items)
                ],
            )

    def set_batch_status(self, batch_id: str, status: str) -> None:
        """更新批量任务的状态。"""
        with self.connect() as conn:
            conn.execute("UPDATE batches SET status = ? WHERE id = ?", (status, batch_id))

    def fail_item(self, batch_id: str, index: int, error: str) -> None:
        """一张图检测失败：记下原因，进度加一，失败数加一。"""
        with self.connect() as conn:
            conn.execute(
                "UPDATE batch_items SET status = 'failed', error = ? WHERE batch_id = ? AND idx = ?",
                (error, batch_id, index),
            )
            conn.execute(
                "UPDATE batches SET done = done + 1, failed = failed + 1 WHERE id = ?", (batch_id,)
            )

    def fail_unfinished(self, reason: str, batch_id: str | None = None) -> int:
        """把排队中、进行中的任务标为失败：没做的图记为失败并写明原因。返回任务个数。

        Args:
            batch_id: 只处理这一个任务；不给时处理全部（后端重启时）。
        """
        with self.connect() as conn:
            sql = "SELECT id FROM batches WHERE status IN ('queued', 'running')"
            args: tuple[str, ...] = ()
            if batch_id is not None:
                sql, args = sql + " AND id = ?", (batch_id,)
            ids = [r["id"] for r in conn.execute(sql, args)]
            for one in ids:
                pending = conn.execute(
                    "UPDATE batch_items SET status = 'failed', error = ? "
                    "WHERE batch_id = ? AND status = 'pending'",
                    (reason, one),
                ).rowcount
                conn.execute(
                    "UPDATE batches SET status = 'failed', done = done + ?, failed = failed + ? WHERE id = ?",
                    (pending, pending, one),
                )
        return len(ids)

    def get_batch(self, batch_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        """批量任务和它的每张图（带检测成功时的违规判定）；没有时为 None。"""
        with self.connect() as conn:
            batch = conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
            if batch is None:
                return None
            items = conn.execute(
                "SELECT i.idx, i.filename, i.status, i.record_id, i.error, r.violation "
                "FROM batch_items i LEFT JOIN records r ON r.id = i.record_id "
                "WHERE i.batch_id = ? ORDER BY i.idx",
                (batch_id,),
            ).fetchall()
        return dict(batch), [dict(i) for i in items]

    # ------------------------------------------------------------ 查询与统计
    def list_records(
        self, where: tuple[str, list[Any]], *, offset: int, limit: int
    ) -> tuple[int, list[dict[str, Any]]]:
        """一页历史记录（新的在前）和符合条件的总数。where 来自 history.Filters.where()。"""
        clause, args = where
        with self.connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM records{clause}", args).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM records{clause} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return total, [dict(r) for r in rows]

    def daily_counts(self, where: tuple[str, list[Any]]) -> dict[str, tuple[int, int]]:
        """按天的（检测张数，违规张数）。"""
        clause, args = where
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS images, SUM(violation) AS bad "
                f"FROM records{clause} GROUP BY day",
                args,
            ).fetchall()
        return {r["day"]: (r["images"], r["bad"] or 0) for r in rows}

    def recorded_models(self) -> list[dict[str, Any]]:
        """历史里出现过的模型（最近用过的在前）。"""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT model_ref AS ref, model_name AS display_name, COUNT(*) AS records, "
                "MAX(created_at) AS last FROM records GROUP BY model_ref ORDER BY last DESC"
            ).fetchall()
        return [{k: r[k] for k in ("ref", "display_name", "records")} for r in rows]

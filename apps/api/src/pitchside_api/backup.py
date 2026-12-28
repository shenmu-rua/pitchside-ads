"""Web 端数据的备份与恢复（D10，FR-DP13，ADR 0034）：pitchside-api backup、pitchside-api restore。

备份（服务运行时也可以做）：
- 先用 SQLite 的在线备份接口给数据库拍一份一致的快照，再复制 images/。顺序不能反：库里引用的图一定都已在磁盘上，
  拷图期间新存的图只是多出来，没有坏处。直接复制正在写的 app.db 不行：WAL 里可能还有没合并的内容。
- 整份备份先写进同一目录下以点开头的临时目录，清单写好之后再改名成正式的名字：看得到的备份一定是完整的。
- 备份目录不能在工作区里：工作区里的每个位置都要在区域表登记（AGENTS.md 第 15 条），而且备份和原件放在一起没有意义。
- 目录里有 manifest.json（版本、表结构版本、记录数、时间）和 SHA256SUMS（每个文件的哈希，sha256sum -c 也能核对）。

恢复：
- 先核对 SHA256SUMS 里每个文件的哈希，再看表结构版本：比这个程序新的不恢复（和打开数据库时同一条规矩）。
- 只恢复到还没有 Web 端数据库的工作区：已有的数据库一律不碰，也不删除任何文件（AGENTS.md 第 16 条）。
  服务一启动就会建库，所以正在运行的服务的数据也不可能被换掉。
- 默认只检查、列出将要做什么，加 --yes 才执行（AGENTS.md 第 17 条）。先拷图片，最后原子地放数据库：
  数据库是“恢复完成”的标志，中途失败可以直接重来。
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path, PurePosixPath

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import atomic_write_text, read_json, write_json
from pitchside_ads.common.paths import get_workspace
from pitchside_api.db import DB_FILE, SCHEMA_VERSION, Database, api_dir
from pitchside_api.storage import IMAGES_DIR

logger = logging.getLogger(__name__)
BACKUP_PREFIX = "pitchside-api-"
MANIFEST = "manifest.json"
SUMS = "SHA256SUMS"
FORMAT = 1  # 备份目录的格式版本：格式变了加一，旧程序拒绝读新格式
DB_SIDE_FILES = ("-wal", "-shm")  # SQLite 的 WAL 文件：旧的留着会被套到新恢复的库上


class BackupError(PitchsideError):
    """备份或恢复做不了：位置不对、备份不完整、版本不对、目标已经有数据。"""


@dataclass(frozen=True)
class BackupInfo:
    """一份备份的概要。"""

    path: Path
    schema_version: int
    records: int
    images: int
    size: int  # 字节


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(source: Path, target: Path) -> tuple[int, int]:
    """把数据库拍一份一致的快照写到 target，返回（表结构版本、记录数）。快照改成普通日志模式，单个文件就是全部。"""
    src = sqlite3.connect(source, timeout=10)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
        schema = dst.execute("PRAGMA user_version").fetchone()[0]
        records = dst.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    finally:
        dst.close()
        src.close()
    return schema, records


def create_backup(out_dir: Path, *, now: datetime | None = None) -> BackupInfo:
    """做一份备份，放在 out_dir/pitchside-api-<时间>/。

    Raises:
        BackupError: 工作区里还没有数据库；out_dir 在工作区里；同名备份已经存在。
    """
    source = api_dir() / DB_FILE
    if not source.is_file():
        raise BackupError(
            "工作区里还没有 Web 端的数据库",
            hint="确认 PITCHSIDE_HOME 指向正在使用的工作区；pitchside-api 启动过一次才会建库",
        )
    workspace = get_workspace().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    if out_dir == workspace or workspace in out_dir.parents:
        raise BackupError(
            f"备份目录 {out_dir} 在工作区里",
            hint="换一个工作区以外的目录，最好在另一块磁盘上；容器里用挂载的 /backups",
        )
    stamp = (now or datetime.now().astimezone()).strftime("%Y%m%d-%H%M%S")
    final = out_dir / f"{BACKUP_PREFIX}{stamp}"
    if final.exists():
        raise BackupError(f"{final} 已经存在", hint="隔一秒再执行，或者换一个备份目录")
    tmp = out_dir / f".{final.name}.tmp-{os.getpid()}"
    tmp.mkdir(parents=True)
    try:
        schema, records = _snapshot(source, tmp / DB_FILE)
        files = [DB_FILE]
        images = api_dir() / IMAGES_DIR
        if images.is_dir():
            for path in sorted(p for p in images.rglob("*") if p.is_file()):
                if path.name.startswith("."):
                    continue  # 原子写入的临时文件：写了一半，不是数据
                rel = path.relative_to(api_dir()).as_posix()
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, tmp / rel)
                files.append(rel)
        sums = [f"{_sha256(tmp / rel)}  {rel}" for rel in files]
        atomic_write_text(tmp / SUMS, "\n".join(sums) + "\n")
        size = sum((tmp / rel).stat().st_size for rel in files)
        write_json(
            tmp / MANIFEST,
            {
                "format": FORMAT,
                "app_version": version("pitchside-api"),
                "core_version": version("pitchside-ads"),
                "schema_version": schema,
                "records": records,
                "images": len(files) - 1,
                "bytes": size,
                "created_at": (now or datetime.now().astimezone()).isoformat(timespec="seconds"),
                "workspace": str(workspace),
            },
        )
        tmp.replace(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # 只删自己刚建的临时目录，它在工作区以外
        raise
    return BackupInfo(final, schema, records, len(files) - 1, size)


@dataclass(frozen=True)
class RestorePlan:
    """核对过的恢复计划：从哪份备份、恢复哪些文件、恢复到哪里。"""

    source: Path
    target: Path
    files: tuple[str, ...]
    schema_version: int
    records: int
    size: int


def _safe_rel(rel: str) -> bool:
    """清单里的路径只能是 app.db 或 images/ 下的相对路径：不许 ..、不许绝对路径。"""
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts or "\\" in rel:
        return False
    return rel == DB_FILE or (path.parts[0] == IMAGES_DIR and len(path.parts) > 1)


def plan_restore(source: Path) -> RestorePlan:
    """核对一份备份，看能不能恢复到当前工作区。只读，不改动任何东西。

    Raises:
        BackupError: 不是备份目录、格式不认识、哈希对不上、表结构比程序新、当前工作区已经有数据库。
    """
    source = Path(source).expanduser().resolve()
    if not (source / MANIFEST).is_file() or not (source / SUMS).is_file():
        raise BackupError(
            f"{source} 不是 pitchside-api 的备份目录（没有 {MANIFEST} 或 {SUMS}）",
            hint="给出 pitchside-api backup 生成的 pitchside-api-<时间> 目录",
        )
    manifest = read_json(source / MANIFEST)
    if manifest.get("format") != FORMAT:
        raise BackupError(
            f"备份格式 {manifest.get('format')} 不认识（这个版本只认 {FORMAT}）",
            hint="用做这份备份的 pitchside-api 版本来恢复",
        )
    schema = int(manifest["schema_version"])
    if schema > SCHEMA_VERSION:
        raise BackupError(
            f"备份的表结构版本是 {schema}，这个版本的 pitchside-api 只认识到 {SCHEMA_VERSION}",
            hint="升级 pitchside-api 之后再恢复",
        )
    files = []
    for line in (source / SUMS).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if not _safe_rel(rel):
            raise BackupError(f"清单里有不该出现的路径：{rel}", hint="备份被改动过，不要恢复它")
        if not (source / rel).is_file() or _sha256(source / rel) != digest:
            raise BackupError(
                f"备份里的 {rel} 缺失或与清单的哈希不一致",
                hint="备份不完整或被改动过；换一份备份",
            )
        files.append(rel)
    if DB_FILE not in files:
        raise BackupError(f"备份里没有 {DB_FILE}", hint="备份不完整；换一份备份")
    target = api_dir()
    existing = [target / f"{DB_FILE}{side}" for side in ("", *DB_SIDE_FILES)]
    if any(path.exists() for path in existing):
        raise BackupError(
            f"这个工作区已经有 Web 端的数据库（{target / DB_FILE}）",
            hint="只恢复到新的工作区：pitchside init 一个空工作区，PITCHSIDE_HOME 指过去；恢复时停掉 pitchside-api",
        )
    files.sort(key=lambda rel: rel == DB_FILE)  # 数据库放最后：它是“恢复完成”的标志
    size = sum((source / rel).stat().st_size for rel in files)
    return RestorePlan(source, target, tuple(files), schema, int(manifest["records"]), size)


def _place(src: Path, dst: Path) -> None:
    """把一个文件原子地放到 dst：先拷成同目录下的临时文件，再改名。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def restore(plan: RestorePlan) -> None:
    """按计划恢复。图片先放，数据库最后放；放之前再确认一次目标还没有数据库。

    Raises:
        BackupError: 核对之后有人在目标工作区建了数据库（比如启动了 pitchside-api）。
    """
    for rel in plan.files:
        if rel == DB_FILE and (plan.target / DB_FILE).exists():
            raise BackupError(
                "恢复期间工作区里出现了数据库：可能有 pitchside-api 在运行",
                hint="停掉 pitchside-api 再恢复；已经拷好的图片会被下次恢复原样覆盖",
            )
        _place(plan.source / rel, plan.target / rel)
    Database(plan.target / DB_FILE)  # 打开一次：旧版本的备份在这里补上迁移，打不开就在这里报错
    logger.debug("恢复完成：%s → %s", plan.source, plan.target)

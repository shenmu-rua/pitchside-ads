"""只在停服后操作足球资料副本。无 Web 路由，也不读取应用密钥。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as ZlibError

from pitchside_api import football_acceptance as acceptance
from pitchside_api import football_operations as operations
from pitchside_api import football_store as store

_MIB = 1024**2
DEFAULT_LIMIT = 16 * 1024**3
_RESERVE = 1024**3
_MAX_FILES = 100_000
_MAX_JSON = 64 * _MIB
_MAX_MANIFEST = 40 * _MIB
_DB = "football.sqlite3"
_INDEX = "manifest.jsonl"
_JOB = r"[a-f0-9]{32}"
_REPORT = r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}"
_ISSUED = re.compile(r"r([1-9][0-9]*)-[0-9a-f]{16}")
_PICTURE = r"frames/[0-9]{1,20}/(?:original\.jpg|overlay\.jpg|mask\.png)"
_FILE = re.compile(
    rf"jobs/{_JOB}/(?:"
    r"source\.(?:mp4|mov|avi|mkv|webm|m4v|mjpeg|jpg|jpeg|png|webp|bmp|tif|tiff)"
    rf"|frames\.json|{_PICTURE}|reports/{_REPORT}(?:\.zip|/(?:report\.(?:pdf|md)|facts\.json"
    rf"|SHA256SUMS|verify\.py|csv/[a-z_]+\.csv|{_PICTURE})))"
)
_DIR = re.compile(
    rf"jobs(?:/{_JOB}(?:/frames(?:/[0-9]{{1,20}})?|/reports(?:/{_REPORT}(?:/csv|/frames(?:/[0-9]{{1,20}})?)?)?)?)?"
)
_HEX = re.compile(r"[0-9a-f]{64}")


class RecoveryError(store.StoreError):
    """输入、空间、完整性或存储介质不满足安全复制条件。"""


def _require(condition, message):
    if not condition:
        raise RecoveryError(message)


@contextmanager
def _guard():
    try:
        yield
    except RecoveryError:
        raise
    except (
        OSError,
        BadZipFile,
        ZlibError,
        EOFError,
        sqlite3.Error,
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
        OverflowError,
        AttributeError,
        IndexError,
        store.StoreError,
    ):
        raise RecoveryError("离线资料校验失败，请核对结构、权限、摘要及剩余空间") from None


def _clean(path: Path) -> bool:
    return not (path.is_symlink() or path.is_junction())


def _local(path: Path) -> Path:
    raw = Path(path)
    _require(not str(raw).startswith(("//", "\\\\")) and ".." not in raw.parts, "只接受本机目录")
    path = raw.absolute()
    for part in (*reversed(path.parents), path):
        _require(_clean(part), "不能通过链接或目录联接访问资料")
    return path


def _destination(source: Path, target: Path) -> Path:
    target = _local(target)
    _require(
        not source.is_relative_to(target) and not target.is_relative_to(source),
        "资料与目标目录不能相互包含",
    )
    _require(not target.exists() and _clean(target), "只允许全新的目标目录")
    return target


def _space(target: Path, size: int) -> None:
    parent = next(p for p in target.parents if p.exists())
    _require(
        parent.is_dir() and shutil.disk_usage(parent).free >= _RESERVE + size,
        "可用空间不足，复制后至少保留 1 GiB",
    )


def _mark(file: Path):
    stat = file.stat(follow_symlinks=False)
    _require(_clean(file) and file.is_file() and stat.st_nlink == 1, "发现链接或非常规文件")
    return (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)


@dataclass(frozen=True)
class _Item:
    name: str
    mark: tuple
    sha: str


def _read(file: Path, mark: tuple, *, target: Path | None = None) -> str:
    digest = hashlib.sha256()
    _require(_mark(file) == mark, "读取前资料已改变")
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
    with file.open("rb") as src:
        dst = target.open("xb") if target is not None else None
        try:
            remaining = mark[0]
            while remaining:
                block = src.read(min(_MIB, remaining))
                _require(block, "资料被截断")
                digest.update(block)
                remaining -= len(block)
                if dst is not None:
                    dst.write(block)
            _require(not src.read(1), "资料在复制时增长")
            if dst is not None:
                dst.flush()
                os.fsync(dst.fileno())
        finally:
            if dst is not None:
                dst.close()
    _require(_mark(file) == mark, "处理期间资料已改变")
    return digest.hexdigest()


def _inventory(root: Path, limit: int, *, backup: bool) -> dict[str, tuple]:
    _require(type(limit) is int and limit > 0 and root.is_dir(), "需要可读目录和正整数容量限制")
    for side in ("-wal", "-shm", "-journal"):
        extra = root / (_DB + side)
        _require(_clean(extra) and not extra.exists(), "请先正常停服并完成 SQLite 日志合并")
    files = {}
    total = 0
    pending = [root]
    count = 0
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            if path.parent == root and not backup and name not in ("jobs", _DB):
                continue
            count += 1
            _require(count <= 2 * _MAX_FILES and _clean(path), "目录超限或包含链接")
            if path.is_dir():
                _require(_DIR.fullmatch(name), "发现未识别的任务目录")
                pending.append(path)
                continue
            if backup and name == _INDEX:
                _require(_mark(path)[0] <= _MAX_MANIFEST, "清单超出上限")
                continue
            _require(name == _DB or _FILE.fullmatch(name), "发现未识别的业务文件")
            mark = _mark(path)
            total += mark[0]
            _require(total <= limit and len(files) < _MAX_FILES, "业务资料超出总大小或文件数限制")
            files[name] = mark
    _require(_DB in files, "找不到足球业务库")
    return dict(sorted(files.items()))


def _catalog(root: Path, limit: int, *, backup: bool) -> dict[str, _Item]:
    entries = _inventory(root, limit, backup=backup)
    return {n: _Item(n, m, _read(root / n, m)) for n, m in entries.items()}


def _canonical(data) -> bytes:
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def _schema(c):
    _require(store._version(c) == store.SCHEMA_VERSION, "需先在独立副本完成数据库迁移")
    query = "SELECT name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
    with closing(sqlite3.connect(":memory:")) as ref:
        for version in range(1, store.SCHEMA_VERSION + 1):
            for sql in store._MIGRATIONS[version]:
                ref.execute(sql)
        if c.execute("SELECT 1 FROM sqlite_master WHERE name GLOB 'acceptance_*'").fetchone():
            acceptance._schema(c)
            acceptance._schema(ref, initialize=True)
        if c.execute("SELECT 1 FROM sqlite_master WHERE name GLOB 'operations_*'").fetchone():
            operations._schema(c)
            operations._schema(ref, initialize=True)
        expected = list(ref.execute(query))
        _require(
            c.execute(query).fetchmany(len(expected) + 1) == expected,
            "数据库表、索引或保护触发器与当前版本不符",
        )
    _require(
        c.execute("PRAGMA integrity_check(1)").fetchone() == ("ok",)
        and not c.execute("PRAGMA foreign_key_check").fetchone(),
        "数据库完整性检查未通过",
    )
    tables = [name for name, sql in expected if sql.startswith("CREATE TABLE")]
    for table in tables:
        # 表名均出自代码内的迁移定义。逐行检查，绝不将原值放入错误或日志。
        for row in c.execute(f'SELECT * FROM "{table}"'):
            for item in row:
                _require(type(item) is not bytes, "业务记录包含未识别的二进制内容")
                if type(item) is str:
                    store._safe(item)
    if "operations_schema" in tables:
        operations._verify_records(c)
    return "acceptance_schema" in tables


def _publications(c) -> int:
    count = 0
    previous = None
    for job, version, revision, sha, snapshot in c.execute(
        "SELECT job_id,version,revision,sha256,snapshot FROM acceptance_publications ORDER BY job_id,version"
    ):
        data = json.loads(snapshot)
        expected = 1 if not previous or previous[0] != job else previous[1] + 1
        published = c.execute(
            "SELECT seq FROM acceptance_events WHERE job_id=? AND version=? AND action='publish' AND revision=?",
            (job, version, revision),
        ).fetchone()
        report = c.execute(
            "SELECT report FROM reports WHERE job_id=? AND revision=?", (job, revision)
        ).fetchone()
        _require(
            version == expected
            and data["job_id"] == job
            and data["version"] == version
            and data["revision"] == revision
            and acceptance._sha(data) == sha
            and published
            and report
            and acceptance._sha(json.loads(report[0])) == data["report_sha256"],
            "历史发布记录、报告修订或摘要不一致",
        )
        decisions = []
        for role, actor, at, payload in c.execute(
            "SELECT role,actor,at,payload FROM acceptance_events WHERE job_id=? AND version=? AND action='decide' ORDER BY seq",
            (job, version),
        ):
            decisions.append(
                {
                    **json.loads(payload),
                    "actor": actor,
                    "role": role,
                    "at": at,
                    "version": version,
                    "revision": revision,
                }
            )
        acceptance._check_decisions(data, sha, decisions)
        previous = job, version
        count += 1
    _require(
        not c.execute(
            "SELECT 1 FROM acceptance_events GROUP BY job_id HAVING count(*)!=max(seq) OR min(seq)!=1 LIMIT 1"
        ).fetchone(),
        "验收事件序号不连续",
    )
    return count


def _frames(root, job, summary, items):
    prefix = f"jobs/{job}/"
    name = prefix + "frames.json"
    _require(name in items and items[name].mark[0] <= _MAX_JSON, "帧清单缺失或过大")
    with (root / name).open("rb") as stream:
        raw = stream.read(_MAX_JSON + 1)
    _require(
        len(raw) == items[name].mark[0] and hashlib.sha256(raw).hexdigest() == items[name].sha,
        "帧清单读取不一致",
    )
    text = raw.decode("utf-8-sig")
    store._safe(text)
    frames = json.loads(text)
    _require(
        type(frames) is list
        and hashlib.sha256(_canonical(frames)).hexdigest() == summary["frames_sha256"],
        "帧的规范摘要与任务记录不符",
    )
    expected = set()
    previous = -1
    for row in frames:
        index = row["frame_index"]
        _require(type(index) is int and index > previous, "帧序号重复或倒退")
        previous = index
        _require(
            len({row[label] is None for label in ("original", "overlay", "mask")}) == 1,
            "同一帧的原图、叠加图与掩膜必须同时存在或同时缺失",
        )
        for label in ("original", "overlay", "mask"):
            path, sha = row[label], row[label + "_sha256"]
            if path is None:
                _require(sha is None, "缺图与摘要不符")
                continue
            suffix = "png" if label == "mask" else "jpg"
            key = prefix + path
            _require(
                path == f"frames/{index:09d}/{label}.{suffix}"
                and key in items
                and items[key].sha == sha,
                "证据图与帧清单不一致",
            )
            expected.add(key)
    _require(
        expected == {n for n in items if n.startswith(prefix + "frames/")}, "存在孤立的帧证据文件"
    )


def _archive(path, expected):
    """不解压，不执行脚本，逐项核对目录、大小、CRC 和内容摘要。"""
    with ZipFile(path) as archive:
        entries = archive.infolist()
        _require(len(entries) == len(expected), "报告 ZIP 条目数不符")
        seen = set()
        for entry in entries:
            name = entry.filename
            _require(
                name == entry.orig_filename
                and name not in seen
                and name in expected
                and not entry.flag_bits & (1 | 32 | 64)
                and entry.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                and (entry.external_attr >> 16) & 0o170000 in (0, 0o100000)
                and entry.file_size == expected[name].mark[0],
                "报告 ZIP 包含未知、重复或不安全的条目",
            )
            seen.add(name)
            digest = hashlib.sha256()
            remaining = entry.file_size
            with archive.open(entry) as stream:
                while remaining:
                    block = stream.read(min(remaining, _MIB))
                    _require(block, "报告 ZIP 条目被截断")
                    digest.update(block)
                    remaining -= len(block)
                _require(not stream.read(1), "报告 ZIP 条目超限")
            _require(digest.hexdigest() == expected[name].sha, "报告 ZIP 与目录内容不符")


def _issued_reports(c, job, base, items):
    """按任务和修订交叉核对全部导出，不能仅凭磁盘上剩下的完整文件对判断。"""
    prefix = base + "reports/"
    expected = set()
    for revision, raw in c.execute(
        "SELECT revision, reason FROM audit WHERE job_id=? AND action='exported'", (job,)
    ):
        entry = json.loads(raw)
        folder = entry["directory"]
        match = _ISSUED.fullmatch(folder)
        archive = items.get(prefix + folder + ".zip")
        manifest = items.get(prefix + folder + "/SHA256SUMS")
        _require(
            match
            and match[1] == str(revision)
            and type(entry["revision"]) is int
            and entry["revision"] == revision
            and folder not in expected
            and entry["archive"] == folder + ".zip"
            and archive
            and manifest
            and entry["archive_sha256"] == entry["sha256"] == archive.sha
            and entry["manifest_sha256"] == manifest.sha,
            "导出审计与报告修订、归档或清单摘要不一致",
        )
        expected.add(folder)
    return expected


def _reports(root, base, items, issued):
    for name in items:
        if not name.startswith(base + "reports/") or not name.endswith("/SHA256SUMS"):
            continue
        prefix = name.removesuffix("SHA256SUMS")
        folder = prefix.rstrip("/").rsplit("/", 1)[1]
        _require(
            folder in issued or not _ISSUED.fullmatch(folder),
            "正式报告缺少导出审计",
        )
        listed = set()
        with (root / name).open("rb") as file:
            while line := file.readline(512):
                sha, sep, rel = line.decode("ascii").rstrip("\r\n").partition("  ")
                key = prefix + rel
                _require(
                    sep
                    and key != name
                    and key in items
                    and key not in listed
                    and items[key].sha == sha,
                    "报告内清单存在缺失、重复或内容摘要不匹配",
                )
                listed.add(key)
        _require(
            listed == {n for n in items if n.startswith(prefix) and n != name}
            and {prefix + "facts.json", prefix + "report.md", prefix + "verify.py"}.issubset(
                listed
            ),
            "报告目录与证据清单不一致",
        )
        packed = prefix.rstrip("/") + ".zip"
        _require(packed in items, "报告 ZIP 缺失")
        _archive(root / packed, {n[len(prefix) :]: items[n] for n in listed | {name}})
    for name in items:
        if name.startswith(base + "reports/"):
            rel = name[len(base + "reports/") :]
            folder = rel.split("/", 1)[0].removesuffix(".zip")
            stem = base + "reports/" + folder
            _require(
                stem + "/SHA256SUMS" in items and stem + ".zip" in items,
                "发布目录和压缩包未成对留存",
            )


def _inspect(root: Path, items: dict[str, _Item], *, snapshot: Path | None = None) -> dict:
    db = root / _DB
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=2)) as c:
        c.execute("PRAGMA trusted_schema=OFF")
        c.execute("PRAGMA cache_size=-4096")
        c.execute("PRAGMA mmap_size=0")
        c.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 * _MIB)
        installed = _schema(c)
        _require(
            not c.execute(
                "SELECT 1 FROM jobs WHERE status IN ('running','queued') LIMIT 1"
            ).fetchone(),
            "请先结清正在运行或排队的任务",
        )
        groups = {}
        for name, item in items.items():
            if name != _DB:
                groups.setdefault(name.split("/")[1], {})[name] = item
        jobs = 0
        for job, kind, status, raw in c.execute(
            "SELECT j.id,b.source_kind,j.status,j.summary FROM jobs j JOIN broadcasts b ON b.id=j.video_id"
        ):
            _require(re.fullmatch(_JOB, job), "任务编号无效")
            files = groups.pop(job, {})
            base = f"jobs/{job}/"
            sources = [entry for n, entry in files.items() if n.startswith(base + "source.")]
            stream = kind in ("stream", "camera")
            _require(len(sources) <= 1 and not (stream and sources), "来源类型和文件数量不符")
            if status == "finished":
                summary = json.loads(raw)
                if not stream:
                    _require(
                        sources and sources[0].sha == summary.get("source_sha256"),
                        "原始媒体缺失或摘要不符",
                    )
                _frames(root, job, summary, files)
            _reports(root, base, files, _issued_reports(c, job, base, files))
            jobs += 1
        _require(not groups, "存在未登记的任务文件")
        info = {
            "jobs": jobs,
            "versions": c.execute("SELECT count(*) FROM reports").fetchone()[0],
            "publications": _publications(c) if installed else 0,
            "schema_version": store.SCHEMA_VERSION,
        }
        if snapshot is not None:
            # 源库以不可写模式打开。清理快照中的自由页和已删记录，排除 WAL 及本地凭据配置。
            c.execute("VACUUM INTO ?", (str(snapshot),))
        return info


def _size(items) -> int:
    return sum(item.mark[0] for item in items.values())


def _index(info, items):
    yield (
        _canonical(
            {
                "kind": "football-recovery",
                "version": 1,
                **info,
                "files": len(items),
                "bytes": _size(items),
            }
        )
        + b"\n"
    )
    for item in items.values():
        yield _canonical([item.name, item.mark[0], item.sha]) + b"\n"


def _seal(root, info, items, *, write: bool, pinned=None):
    manifest = root / _INDEX
    sha = hashlib.sha256()
    count = 0
    if pinned is not None:
        _require(type(pinned) is str and _HEX.fullmatch(pinned), "清单摘要格式无效")
    if not write:
        _require(_mark(manifest)[0] <= _MAX_MANIFEST, "清单体积超限")
    with manifest.open("xb" if write else "rb") as stream:
        for line in _index(info, items):
            count += len(line)
            _require(count <= _MAX_MANIFEST, "清单体积超限")
            sha.update(line)
            if write:
                stream.write(line)
            else:
                _require(stream.read(len(line)) == line, "业务资料与备份清单不符")
        if write:
            stream.flush()
            os.fsync(stream.fileno())
        else:
            _require(not stream.read(1), "备份清单带有额外内容")
    result = sha.hexdigest()
    _require(pinned is None or result == pinned, "独立清单摘要不匹配")
    return {**info, "files": len(items), "bytes": _size(items), "manifest_sha256": result}


def _still(root, items, limit, *, backup):
    _require(
        _inventory(root, limit, backup=backup) == {n: i.mark for n, i in items.items()},
        "处理期间资料目录发生变化，请重新执行",
    )


def _verify(root, limit, pinned):
    items = _catalog(root, limit, backup=True)
    info = _inspect(root, items)
    result = _seal(root, info, items, write=False, pinned=pinned)
    _still(root, items, limit, backup=True)
    return result, items


def _copy(root, folder, items, limit, *, snapshot: bool):
    for i, item in enumerate(items.values()):
        if snapshot and item.name == _DB:
            continue
        if i % 64 == 0 or item.mark[0] > 32 * _MIB:
            _space(folder, item.mark[0])
        _require(
            _read(root / item.name, item.mark, target=folder / item.name) == item.sha,
            "复制前后资料发生变化",
        )
    _still(root, items, limit, backup=not snapshot)


@contextmanager
def _staging(target: Path, size: int):
    _space(target, size)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".football-") as tmp:
        ready = Path(tmp) / "data"
        ready.mkdir()
        yield ready
        _space(target, 0)
        _require(not target.exists() and _clean(target), "目标目录已被占用")
        ready.rename(target)


def create_backup(root: Path, target: Path, *, max_bytes: int = DEFAULT_LIMIT) -> dict:
    """只备份白名单业务文件。清单和数据同时发布到全新目录。"""
    with _guard():
        source = _local(root)
        destination = _destination(source, target)
        marks = _inventory(source, max_bytes, backup=False)
        _space(destination, sum(m[0] for m in marks.values()) + _MAX_MANIFEST)
        items = _catalog(source, max_bytes, backup=False)
        with _staging(destination, _size(items) + _MAX_MANIFEST) as folder:
            before = _inspect(source, items, snapshot=folder / _DB)
            _copy(source, folder, items, max_bytes, snapshot=True)
            stored = _catalog(folder, max_bytes, backup=True)
            info = _inspect(folder, stored)
            _require(
                before == info
                and stored.keys() == items.keys()
                and all(stored[n].sha == entry.sha for n, entry in items.items() if n != _DB),
                "快照与原始记录不一致",
            )
            result = _seal(folder, info, stored, write=True)
            _still(source, items, max_bytes, backup=False)
        return result


def verify_backup(
    source: Path, *, manifest_sha256: str | None = None, max_bytes: int = DEFAULT_LIMIT
) -> dict:
    """严格只读。不会初始化数据库、合并日志或执行备份中的校验脚本。"""
    with _guard():
        result, _ = _verify(_local(source), max_bytes, manifest_sha256)
        return result


def restore_backup(
    source: Path,
    target: Path,
    *,
    apply: bool = False,
    manifest_sha256: str | None = None,
    max_bytes: int = DEFAULT_LIMIT,
) -> dict:
    """默认检查，不创建任何新目录。只有明确的布尔真值才允许发布恢复副本。"""
    with _guard():
        root = _local(source)
        destination = _destination(root, target)
        result, items = _verify(root, max_bytes, manifest_sha256)
        _space(destination, result["bytes"])
        if apply is True:
            with _staging(destination, result["bytes"]) as folder:
                _copy(root, folder, items, max_bytes, snapshot=False)
                copied = _catalog(folder, max_bytes, backup=False)
                _require(
                    copied.keys() == items.keys()
                    and all(copied[n].sha == i.sha for n, i in items.items()),
                    "恢复副本与清单不匹配",
                )
                _inspect(folder, copied)
                _seal(
                    root,
                    {k: result[k] for k in ("jobs", "versions", "publications", "schema_version")},
                    items,
                    write=False,
                    pinned=result["manifest_sha256"],
                )
        return {**result, "applied": apply is True}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="离线备份、核对和恢复足球业务资料")
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("backup", "verify", "restore"):
        child = commands.add_parser(action)
        child.add_argument("source", type=Path)
        if action != "verify":
            child.add_argument("target", type=Path)
        if action != "backup":
            child.add_argument("--manifest-sha256")
        if action == "restore":
            child.add_argument("--apply", action="store_true", help="校验成功后写入全新目录")
        child.add_argument("--max-bytes", type=int, default=DEFAULT_LIMIT)
    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    try:
        if action == "backup":
            args["root"] = args.pop("source")
            result = create_backup(**args)
        elif action == "restore":
            result = restore_backup(**args)
        else:
            result = verify_backup(**args)
    except RecoveryError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

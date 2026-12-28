"""指纹：对内容计算哈希，内容哪怕变了一个字节，指纹就完全不同（ADR 0016）。

目录名、文件名证明不了“是不是同一份数据”，只有内容的哈希能。这里只提供通用的算法：文件的哈希、
任意数据（字典、列表……）规范化之后的哈希。“数据集的指纹由哪些东西组成”是数据知识，不在这里。

每个指纹都带方案版本，例如 ``fp1:sha256:91ce07…``。将来计算方法改了就升成 fp2，新旧指纹不会被误认为可以比较。

文件哈希可以缓存（HashCache）：文件的大小和修改时间都没变时，直接用上次算出的哈希，不再读一遍文件。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEME = "fp1"  # 指纹方案的版本：计算方法变了就升级
CHUNK = 1024 * 1024  # 读文件时每次读 1 MB，大文件也不会一次读进内存


def canonical_json(data: Any) -> str:
    """把数据写成唯一确定的 JSON 文字：键按字母排序、没有多余空格、中文不转义。

    同样的内容，不管字典里键的先后顺序如何，写出来都一模一样，算出的哈希才稳定。
    元组写成列表，路径写成正斜杠的字符串。
    """
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_default
    )


def fingerprint_of(data: Any) -> str:
    """任意数据的指纹：规范 JSON 的 SHA-256，带方案版本。"""
    digest = hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()
    return f"{SCHEME}:sha256:{digest}"


def hash_file(path: Path, algorithm: str = "sha256") -> str:
    """文件内容的哈希（十六进制），默认 SHA-256。分块读取，几个 GB 的文件也只占 1 MB 内存。

    algorithm 可以换成 "md5" 等 hashlib 认识的算法：模型说明里的权重校验值沿用常见的 md5（D5）。
    """
    sha = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        while chunk := f.read(CHUNK):
            sha.update(chunk)
    return sha.hexdigest()


def fingerprint_folder(folder: Path, cache: HashCache | None = None) -> str:
    """一个目录（含子目录）里全部文件的指纹：每个文件的相对路径、大小和内容哈希，按路径排序后算指纹。

    任何一个文件的内容变了、改了名、多了或少了，指纹都会变。目录不存在时当作空目录。
    给出 cache 时，文件哈希先查缓存。
    """
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []
    digest = cache.hash if cache is not None else hash_file
    records = [[p.relative_to(folder).as_posix(), p.stat().st_size, digest(p)] for p in files]
    return fingerprint_of(records)


class HashCache:
    """文件哈希缓存：记下每个文件的路径、大小、修改时间和哈希（ADR 0019）。

    再次需要某个文件的哈希时，先比较大小和修改时间：都没变就直接用记下的值，只有新增和改过的文件
    才真正去读。存放在一个 SQLite 小数据库里（标准库 sqlite3）。它只是加速：删掉只会变慢，不会出错。

    用法：``with HashCache(path) as cache: cache.hash(file)``。退出 with 时保存。

    Attributes:
        hits: 直接用了缓存的次数。
        misses: 真正读文件计算的次数。
    """

    def __init__(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS hashes (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, sha256 TEXT)"
        )
        self.hits = 0
        self.misses = 0

    def hash(self, file: Path) -> str:
        """文件内容的 SHA-256。大小和修改时间都没变时直接用缓存。"""
        digest = self.lookup(file)
        if digest is not None:
            return digest
        digest = hash_file(file)
        self.put(file, digest)
        return digest

    def lookup(self, file: Path) -> str | None:
        """只查缓存：大小和修改时间都没变时返回记下的哈希，否则返回 None（不读文件）。"""
        key, stat = str(Path(file).resolve()), Path(file).stat()
        row = self._db.execute(
            "SELECT size, mtime_ns, sha256 FROM hashes WHERE path = ?", (key,)
        ).fetchone()
        if row is not None and row[0] == stat.st_size and row[1] == stat.st_mtime_ns:
            self.hits += 1
            return row[2]
        self.misses += 1
        return None

    def put(self, file: Path, digest: str) -> None:
        """记下一个文件的哈希（比如别处已经读过这个文件、顺便算好了哈希）。"""
        stat = Path(file).stat()
        self._db.execute(
            "INSERT OR REPLACE INTO hashes VALUES (?, ?, ?, ?)",
            (str(Path(file).resolve()), stat.st_size, stat.st_mtime_ns, digest),
        )

    def close(self) -> None:
        """保存并关闭。"""
        self._db.commit()
        self._db.close()

    def __enter__(self) -> HashCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def short_id(fingerprint: str, length: int = 12) -> str:
    """指纹里哈希部分的前 length 位，用作版本编号这类“短名字”。

    Raises:
        ValueError: 不是本方案的指纹。
    """
    parts = fingerprint.split(":")
    if len(parts) != 3 or parts[0] != SCHEME or parts[1] != "sha256":
        raise ValueError(f"不是 {SCHEME} 方案的指纹：{fingerprint}")
    return parts[2][:length]


def _default(value: Any) -> Any:
    """canonical_json 不认识的类型：路径写成正斜杠的字符串。"""
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"无法计算指纹的类型：{type(value).__name__}")

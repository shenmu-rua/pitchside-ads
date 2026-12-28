"""检查结论缓存（ADR 0019）：重活不重复做的第二层。

文件哈希缓存让“算哈希”不用重读文件；结论缓存更进一步：同一个检查项、同样的参数、同样内容的文件，
上次“能解码”的结论直接复用，连解码都省了。键由检查项名、参数和文件的内容哈希算出，所以文件一变、
参数一变，自然就查不到旧结论。只有结论只取决于这一个文件的检查项才能这样缓存（声明 cacheable）。
和文件哈希缓存一样，它放在 cache/ 下，删了只会变慢。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class ConclusionCache:
    """检查结论缓存：键 → 这次检查发现的问题（不含样本身份）。

    用法：``with ConclusionCache(path) as cache: cache.get(key) / cache.put(key, issues)``。

    Attributes:
        hits: 复用了结论的次数。
        misses: 查不到、需要真正检查的次数。
    """

    def __init__(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS conclusions (key TEXT PRIMARY KEY, issues TEXT)"
        )
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> list[dict[str, Any]] | None:
        """查结论；没有时返回 None。"""
        row = self._db.execute("SELECT issues FROM conclusions WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, issues: list[dict[str, Any]]) -> None:
        """记下结论（没有问题时记一个空列表：“没有问题”也是结论）。"""
        self._db.execute(
            "INSERT OR REPLACE INTO conclusions VALUES (?, ?)",
            (key, json.dumps(issues, ensure_ascii=False)),
        )

    def close(self) -> None:
        """保存并关闭。"""
        self._db.commit()
        self._db.close()

    def __enter__(self) -> ConclusionCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

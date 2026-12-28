"""检查项表 CHECKS（ADR 0018）：聚合执行，一项出错只影响自己。

检查项是一个类，一项一个文件，放在 checks/ 包里，用 @check 登记，声明代价（轻、重）、关口（前置、后置）
和可能报出的问题代码；可配置的参数写在 __init__ 的签名里（* 之后）：

    @check("boxes", description="框越界、宽高为零或过小", cost="light", gate="pre",
           codes=("out_of_bounds", "degenerate", "too_small"))
    class Boxes:
        def __init__(self, *, min_size: float = 2): ...
        def visit(self, sample, ctx): ...    # 前置关口：逐个样本检查，产出 Issue

重检查的 visit 多一个参数 image（ImageData）：图片内容在第一次用到时才读，读过之后几个重检查共享。
需要看完全部样本才能下结论的检查项（比如找重复图），再写一个 finish(ctx)。
后置关口的检查项写 inspect(exported, ctx)：检查划分结果和导出的产物。
检查项只读样本、只提出建议动作，不修改任何数据。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pitchside_ads.common.fingerprint import HashCache
from pitchside_ads.common.registry import Registry, Selection, import_all
from pitchside_ads.data.core.model import Split
from pitchside_ads.data.validate.snapshot import Snapshot

COSTS = ("light", "heavy")  # 轻：只看样本清单；重：要读图片文件
GATES = ("pre", "post", "both")  # 前置：划分之前查样本；后置：导出之后查划分与产物
T = TypeVar("T")


class CheckRegistry(Registry):
    """保留平台检查默认启用的约定。只有声明 opt_in 的扩展必须显式配置。"""

    def select(self, config: Mapping[str, Any] | None, *, where: str) -> Selection:
        selection = super().select(config, where=where)
        chosen = [
            (name, params)
            for name, params in selection.chosen
            if name in (config or {}) or not self.entry(name).meta.get("opt_in")
        ]
        return Selection(chosen, selection.skipped)


CHECKS = CheckRegistry("检查项", mode="collect")


@dataclass(frozen=True)
class Context:
    """检查时检查项能看到的环境。

    Attributes:
        classes: 数据集配置的类别表。
        snapshot: 正在检查的快照。
        cache: 文件哈希缓存；没有时每次都重新计算。
    """

    classes: tuple[str, ...]
    snapshot: Snapshot | None = None
    cache: HashCache | None = None


@dataclass(frozen=True)
class Exported:
    """后置关口检查的对象：导出之后的划分与产物。

    Attributes:
        split: 划分结果。
        folder: 导出的训练格式目录，里面有 data.yaml。
    """

    split: Split
    folder: Path


class ImageData:
    """一张图片的内容，交给重检查使用：一次读图，多处共享（ADR 0019）。

    内容在第一次用到时才读，读过之后几个重检查共用同一份；哈希先查缓存，缓存里没有时用已经读到的
    内容来算（不再单独读一遍），算好后记进缓存。

    Attributes:
        path: 图片文件。
        reads: 实际读了几次文件（不会超过 1）。
    """

    def __init__(self, path: Path, cache: HashCache | None = None) -> None:
        self.path = Path(path)
        self.reads = 0
        self._cache = cache
        self._bytes: bytes | None = None
        self._hash: str | None = None

    def bytes(self) -> bytes:
        """图片文件的全部内容。只在第一次调用时读文件。"""
        if self._bytes is None:
            self._bytes = self.path.read_bytes()
            self.reads += 1
        return self._bytes

    def hash(self) -> str:
        """内容的 SHA-256：先查缓存，没有时用读到的内容计算并记进缓存。"""
        if self._hash is None:
            self._hash = self._cache.lookup(self.path) if self._cache is not None else None
            if self._hash is None:
                self._hash = hashlib.sha256(self.bytes()).hexdigest()
                if self._cache is not None:
                    self._cache.put(self.path, self._hash)
        return self._hash


def check(
    name: str,
    *,
    description: str,
    cost: str,
    gate: str,
    codes: Iterable[str],
    cacheable: bool = False,
    opt_in: bool = False,
) -> Callable[[T], T]:
    """登记一个检查项的装饰器：在 CHECKS.register 的基础上，检查声明的代价、关口和问题代码。

    cacheable 为 True 表示结论只取决于这一个文件的内容和参数，可以按内容哈希缓存（D4 第 6 步）。

    opt_in 为 True 时，配置未提到该项就不参与执行、默认提示或旧数据集的版本设置。

    Raises:
        ValueError: 代价、关口不在规定的范围内，或者没有声明问题代码（检查项的缺陷）。
    """
    codes = tuple(codes)
    if cost not in COSTS or gate not in GATES or not codes:
        raise ValueError(
            f"检查项“{name}”的声明不对：cost 取 {COSTS}，gate 取 {GATES}，codes 不能为空"
        )
    return CHECKS.register(
        name,
        description=description,
        cost=cost,
        gate=gate,
        codes=codes,
        cacheable=cacheable,
        **({"opt_in": True} if opt_in else {}),
    )


def all_codes() -> dict[str, str]:
    """全部检查项声明的问题代码 → 检查项的名字。清洗配置里写的代码必须在这里面。"""
    return {code: entry.name for entry in CHECKS.entries() for code in entry.meta["codes"]}


def meta(name: str) -> dict[str, Any]:
    """检查项的声明（代价、关口、问题代码）。"""
    return CHECKS.entry(name).meta


import_all(
    "pitchside_ads.data.validate.checks", into=CHECKS
)  # 逐个模块隔离导入：一个坏了，其余照常

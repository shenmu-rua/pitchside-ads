"""几种划分方法共用的工具：检查比例，以及“只取决于名字”的稳定数值。

稳定数值 u 由名字的 SHA-256 算出，落在 [0, 1) 之间。它看起来像随机数，但同一个名字永远算出同一个值，
与样本的先后顺序、与别的样本都无关。按 u 落在哪个区间决定去向：

    u < 训练比例 → train；u < 训练比例 + 验证比例 → val；否则 → test
"""

from __future__ import annotations

import hashlib

from pitchside_ads.common.errors import ConfigError

PRECISION = 2**64  # 取哈希的前 16 位十六进制（64 位），分辨率远细于 1%


def check_ratios(ratios: tuple[float, float, float]) -> tuple[float, float, float]:
    """检查训练、验证、测试的比例：都不小于 0，加起来等于 1，训练集不能为 0。合法时原样返回。

    Raises:
        ConfigError: 比例不合法。
    """
    if any(r < 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6 or ratios[0] <= 0:
        raise ConfigError(
            f"划分比例 {list(ratios)} 不合法",
            hint="写三个不小于 0 的数，加起来等于 1，训练集不能为 0，例如 [0.8, 0.1, 0.1]",
        )
    return ratios


def unit(name: str, salt: str = "") -> float:
    """名字对应的稳定数值，落在 [0, 1) 之间。salt 不同，同一个名字会落到不同的位置。"""
    digest = hashlib.sha256(f"{salt}{name}".encode()).hexdigest()
    return int(digest[:16], 16) / PRECISION


def part_of(u: float, ratios: tuple[float, float, float]) -> str:
    """按 u 落在哪个区间决定去向。"""
    if u < ratios[0]:
        return "train"
    if u < ratios[0] + ratios[1]:
        return "val"
    return "test"

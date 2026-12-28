"""比较各个后端的速度（ADR 0027）：用 D0 的 benchmark，先预热，再重复测，看耗时分布。

每次预测一张图，轮流使用给定的图片。一个后端用不了（依赖没装、还没导出、环境不对），记下原因，其余照测。
注意：测的是“这台电脑上、单张图”的耗时；批量、并发、流水线的吞吐量是另一回事（D8 推理）。
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.perf import benchmark
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.predictor import load_predictor


def bench_backends(
    entry: ModelEntry, backends: list[str], images: list[Path], *, repeat: int = 20, warmup: int = 3
) -> dict[str, dict[str, Any]]:
    """逐个后端测速，返回 {后端: 耗时分布（秒）与每秒张数，或者 {"error": 原因}}。"""
    results: dict[str, dict[str, Any]] = {}
    for name in backends:
        try:
            predictor = load_predictor(entry, name, conf=0.25)
            cycle = itertools.cycle(images)
            stats = benchmark(
                lambda p=predictor, c=cycle: p.predict([next(c)]), repeat=repeat, warmup=warmup
            )
        except PitchsideError as exc:
            results[name] = {"error": f"{exc.message}。{exc.hint}"}
            continue
        results[name] = {
            **{k: round(v, 6) for k, v in stats.items()},
            "fps": round(1 / stats["mean_s"], 1),
        }
    return results

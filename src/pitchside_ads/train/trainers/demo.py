"""demo 训练器：不训练任何模型，几秒内产出与真实训练同结构的产物（ADR 0021）。

没装训练框架、没有显卡的电脑上，用它也能走通训练、归档、列出模型的全部流程；测试也用它。产物和真实训练一样：
每一轮回报一行指标，framework/ 下有权重文件和框架自己的结果表。权重是几行文字，不能拿来推理。
同样的数据集版本和种子，产物逐字节相同。
"""

from __future__ import annotations

import difflib
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pitchside_ads.common.fileio import append_csv_row, atomic_write_text
from pitchside_ads.train.registry import TRAINERS, TrainJob, TrainResult

DEFAULTS = {"epochs": 3, "imgsz": 640, "batch": 16}  # demo 认识的全部“框架参数”


@TRAINERS.register(
    "demo",
    description="不训练：几秒内产出与真实训练同结构的产物（测试、没有显卡时用）",
    simulated=True,
    predictor="demo",  # 训练出的模型用哪个预测器运行（D6）
)
class DemoTrainer:
    """演示用的训练器。

    Args:
        seed: 随机种子，决定产出的指标曲线。
        arch: 写进模型说明的架构名。
    """

    def __init__(self, *, seed: int = 0, arch: str = "demo-n") -> None:
        self.seed = seed
        self.arch = arch

    def defaults(self) -> dict[str, Any]:
        """demo 的“框架默认参数”。"""
        return dict(DEFAULTS)

    def preflight(self, job: TrainJob) -> list[str]:
        """像真实的训练框架一样检查参数：不认识的参数名提示相近的写法，轮数和尺寸必须是正整数。"""
        problems = []
        for key in job.framework:
            if key not in DEFAULTS:
                close = difflib.get_close_matches(key, DEFAULTS, n=1, cutoff=0.6)
                guess = (
                    f"是不是想写 {close[0]}？"
                    if close
                    else f"demo 认识的参数：{'、'.join(DEFAULTS)}"
                )
                problems.append(f"framework.{key} 不是 demo 训练器的参数。提示：{guess}")
        for key in ("epochs", "imgsz", "batch"):
            value = job.framework.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                problems.append(f"framework.{key} 应当是正整数，实际是 {value!r}")
        if not job.data_yaml.is_file():
            problems.append(f"找不到 {job.data_yaml}")
        return problems

    def train(
        self, job: TrainJob, out: Path, on_epoch: Callable[[dict[str, Any]], None]
    ) -> TrainResult:
        """产出一条“看起来在变好”的指标曲线和假的权重文件。"""
        rng = random.Random(f"{self.seed}:{job.version.version}")
        epochs = job.framework["epochs"]
        best, best_score = None, -1.0
        for epoch in range(1, epochs + 1):
            progress = epoch / epochs
            row = {
                "epoch": epoch,
                "box_loss": round(2.0 - 0.8 * progress + rng.uniform(-0.05, 0.05), 4),
                "cls_loss": round(2.6 - 1.2 * progress + rng.uniform(-0.05, 0.05), 4),
                "dfl_loss": round(1.4 - 0.3 * progress + rng.uniform(-0.02, 0.02), 4),
                "precision": round(0.4 + 0.4 * progress + rng.uniform(-0.03, 0.03), 4),
                "recall": round(0.3 + 0.4 * progress + rng.uniform(-0.03, 0.03), 4),
                "mAP50": round(0.3 + 0.5 * progress + rng.uniform(-0.03, 0.03), 4),
                "mAP50-95": round(0.15 + 0.35 * progress + rng.uniform(-0.02, 0.02), 4),
                "lr": round(0.01 * (1 - 0.9 * progress), 6),
                "seconds": 0.01,
            }
            append_csv_row(out / "results.csv", row)  # 框架自己的结果表（demo 恰好和平台的列一样）
            on_epoch(row)
            if row["mAP50-95"] > best_score:
                best, best_score = row, row["mAP50-95"]
            atomic_write_text(
                out / "weights" / "last.pt", f"demo weights {job.version.version} epoch {epoch}\n"
            )
        weights = out / "weights" / "best.pt"
        atomic_write_text(weights, f"demo weights {job.version.version} epoch {best['epoch']}\n")
        return TrainResult(
            weights=weights,
            metrics={k: best[k] for k in ("precision", "recall", "mAP50", "mAP50-95")},
            arch=self.arch,
            task=job.task,
            imgsz=job.framework["imgsz"],
        )

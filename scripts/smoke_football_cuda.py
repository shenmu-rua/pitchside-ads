"""可选 CUDA 冒烟。只读本地预训练文件，生成合成像素，不访问任何比赛画面。"""

from __future__ import annotations

import gc
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.models.board_union import load_network, probability_map
from pitchside_ads.train.board_boundary import BoundarySpec, make_criterion
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers import board_union


def _instance(ratio: int):
    import torch
    from ultralytics.nn.tasks import SegmentationModel

    net = SegmentationModel("yolo11s-seg.yaml", nc=1, verbose=False).to("cuda:0").train()
    net.args = SimpleNamespace(
        box=7.5,
        cls=0.5,
        dfl=1.5,
        overlap_mask=True,
        mask_ratio=ratio,
        task="segment",
        compile=False,
        multi_scale=0.0,
    )
    criterion = make_criterion(net, BoundarySpec(1.0, 1.0, 4, 32))
    x = torch.rand(2, 3, 320, 320, device="cuda:0")
    masks = torch.zeros(2, 320 // ratio, 320 // ratio, device=x.device)
    masks[:, 120 // ratio : 200 // ratio, 32 // ratio : 288 // ratio] = 1
    masks[:, 120 // ratio : 184 // ratio, 112 // ratio : 124 // ratio] = 0
    batch = {
        "masks": masks,
        "batch_idx": torch.arange(2, device=x.device),
        "cls": torch.zeros(2, 1, device=x.device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.8, 0.25]] * 2, device=x.device),
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = net(x)
        losses, _ = criterion(outputs, batch)
    losses.sum().backward()
    grad = net.model[0].conv.weight.grad
    if (
        criterion.active_batches != 1
        or not torch.isfinite(losses).all()
        or losses[1] <= 0
        or grad is None
        or not torch.isfinite(grad).all()
        or not grad.count_nonzero()
    ):
        raise click.ClickException("实例分割合成梯度或回调计数异常")
    return {
        "mask_ratio": ratio,
        "seg_loss": float(losses[1].detach()),
        "active_batches": criterion.active_batches,
    }


def _dense(out: Path, gain: float):
    import numpy as np
    import torch

    trainer = TRAINERS.get("board-union")()
    args = {**trainer.defaults(), "epochs": 1, "warmup_epochs": 0, "edge_gain": gain}
    path = out / "synthetic.yaml"
    path.write_text("{}", encoding="utf-8")
    job = SimpleNamespace(framework=args, task="segment", classes=("board",), data_yaml=path)
    rng = np.random.default_rng(args["seed"])

    def samples(source, part, imgsz):
        if part not in ("train", "val") or source is not job or imgsz != 960:
            raise click.ClickException("合成数据分区或输入尺寸不符")
        frames = []
        for i in range(4 if part == "train" else 2):
            x = rng.integers(0, 120, size=(544, 960, 3), dtype=np.uint8)
            y = np.zeros((544, 960), dtype=np.uint8)
            y[160 + i : 212 + i, 72:840] = 1
            y[140:216, 384:400] = 0
            x[y != 0] += 120
            frames.append((x, y))
        return frames

    rows = []
    torch.cuda.reset_peak_memory_stats()
    with patch.object(board_union, "load_frames", samples):
        result = trainer.train(job, out, rows.append)
    peak = torch.cuda.max_memory_allocated()
    net, saved = load_network(result.weights, "cuda:0")
    pixels = probability_map(net, np.zeros((1080, 1920, 3), np.uint8), 960, "cuda:0")
    if (
        len(rows) != 1
        or saved["edge_gain"] != gain
        or not all(math.isfinite(v) for v in rows[0].values())
        or pixels.shape != (1080, 1920)
        or not np.isfinite(pixels).all()
    ):
        raise click.ClickException("稠密分割合成回读异常")
    return {"edge_gain": gain, "peak_allocated_bytes": peak, "seg_loss": rows[0]["seg_loss"]}


@click.command()
def main():
    """检查设备 0 的 BF16 反传和权重回读。不要与正式训练并发占用同一块 GPU。"""
    with diagnostics_to_stderr():
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise click.ClickException("需要原生支持 BF16 的 CUDA 设备")
        results = {"device": torch.cuda.get_device_name(0), "synthetic": True}
        with board_union._seeded(42, torch.device("cuda:0")):
            results["instance"] = [_instance(ratio) for ratio in (4, 2)]
        results["union"] = []
        for gain in (0.0, 1.0):
            gc.collect()
            torch.cuda.empty_cache()
            with TemporaryDirectory() as folder:
                results["union"].append(_dense(Path(folder), gain))
    click.echo(canonical_json(results))


if __name__ == "__main__":
    main()

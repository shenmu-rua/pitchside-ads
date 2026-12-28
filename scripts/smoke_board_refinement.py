"""用同种子父权重及合成图检查高分辨率四相位迁移、片段加权和严格回读。"""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.common.paths import area_dir
from pitchside_ads.data.core.version import find_version
from pitchside_ads.eval.football_holdout import BOARD
from pitchside_ads.models.board_union import ARCH, PHASE_ARCH, load_network, probability_map
from pitchside_ads.train.registry import TRAINERS, TrainJob
from pitchside_ads.train.trainers import board_union


def _synthetic(seed: int, shape: tuple[int, int], count: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    height, width = shape
    result = []
    for i in range(count):
        x = rng.integers(0, 100, (height, width, 3), np.uint8)
        y = np.zeros((height, width), np.uint8)
        y[height // 3 + i : height // 2 + i, width // 8 : width * 7 // 8] = 1
        y[height // 4 : height * 3 // 4, width // 4 : width // 4 + width // 32] = 0
        x[y > 0] += 150
        result.append((x, y))
    return result


def _settings(imgsz: int) -> tuple[tuple[int, int], float]:
    """1536 联合损失保持原验收，1920 只启用预先登记的困难片段项。"""
    if type(imgsz) is not int or imgsz not in (1536, 1920):
        raise ConfigError("合成验收仅接受长边 1536 或 1920")
    return ((1088, 1920), 0.0) if imgsz == 1920 else ((864, 1536), 4.0)


def probe(parent: str, digest: str, seed: int, out: Path, *, imgsz: int = 1536) -> dict:
    import numpy as np
    import torch

    shape, background_gain = _settings(imgsz)
    trainer = TRAINERS.get("board-refine")(parent=parent, parent_sha256=digest)
    args = {
        **trainer.defaults(),
        "seed": seed,
        "imgsz": imgsz,
        "phase": True,
        "epochs": 2,
        "fragment_gain": 2.0,
        "background_gain": background_gain,
        "warmup_epochs": 1,
    }
    device = board_union._device(args)
    yaml = out / "synthetic.yaml"
    yaml.write_text("{}", encoding="utf-8")
    version = find_version(*BOARD.split("@"))
    job = TrainJob(version, yaml, ("board",), args)
    errors = trainer.preflight(job)
    if errors:
        raise ConfigError("，".join(errors))
    path = trainer.input_files()["parent"]
    visits = []

    def samples(source, part, imgsz):
        if source is not job or part not in ("train", "val") or imgsz != shape[1]:
            raise ConfigError("意外的合成输入请求")
        visits.append(part)
        return _synthetic(seed + int(part == "val"), shape, 8 if part == "train" else 4)

    with board_union._seeded(seed, device), torch.inference_mode():
        original, _ = load_network(path, device, expected_arch=ARCH)
        upgraded, _, _ = trainer.initialize(trainer.arguments(job))
        upgraded.to(device).eval()
        x = torch.rand(1, 3, *shape, device=device)
        deltas = {}
        for mode in ("fp32", "bf16"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "bf16"):
                base = original(x)
                changed = upgraded(x)
            deltas[mode] = float((base - changed).abs().max())
            tolerance = 1e-4 if mode == "fp32" else 0.125
            if not torch.allclose(base, changed, rtol=1e-5, atol=tolerance):
                raise ConfigError("四相位迁移的合成初值差异超限")
        del original, upgraded, x, base, changed
    rows = []
    gradients = []
    initialize = trainer.initialize

    def trace(arguments):
        net, arch, objective = initialize(arguments)

        def capture(grad):
            gradients.append(grad.detach().cpu().reshape(4, -1))

        net.detail[-1].weight.register_hook(capture)
        return net, arch, objective

    # 首次 AdamW 步进主要由梯度符号决定。每轮至少两步，避免并列最佳时只保留首步。
    with (
        patch.object(board_union, "load_frames", samples),
        patch.object(trainer, "initialize", trace),
    ):
        result = trainer.train(job, out, rows.append)
    if len(gradients) != 4:
        raise ConfigError("需要记录四次投影层的反向梯度")
    history = torch.stack(gradients)
    min_norm = float(history.norm(dim=2).min())
    max_gap = float((history[:, :1] - history[:, 1:]).abs().max())
    if not torch.isfinite(history).all() or min_norm <= 0 or max_gap <= 0:
        raise ConfigError("四相位梯度非有限、未触发或始终相同")
    doc = read_json(out / "union.json")
    restored, saved = load_network(result.weights, device, expected_arch=PHASE_ARCH)
    pixels = probability_map(restored, np.zeros((1080, 1920, 3), np.uint8), imgsz, device)
    weight = restored.detail[-1].weight.detach()
    difference = float((weight[0] - weight[1:]).abs().max())
    if (
        visits != ["train", "val"]
        or len(rows) != 2
        or not all(math.isfinite(value) for row in rows for value in row.values())
        or saved != trainer.arguments(job)
        or hash_file(path) != digest
        or doc["updates"] != 4
        or doc["shape"] != list(shape)
        or doc["parameters"] != 6086940
        or doc["refinement"]["fragment_steps"] != 4
        or doc["refinement"]["background_steps"] != (4 if background_gain else 0)
        or doc["refinement"]["min_area"] != (2048 if imgsz == 1920 else 1311)
        or doc["refinement"]["band_radius"] != (10 if imgsz == 1920 else 8)
        or doc["peak_allocated_bytes"] <= 0
        or not difference > 0
        or pixels.shape != (1080, 1920)
        or not np.isfinite(pixels).all()
    ):
        raise ConfigError("微调的更新、权重、几何或损失计数异常")
    return {
        "synthetic": True,
        "imgsz": imgsz,
        "background_gain": background_gain,
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "parent": parent,
        "parent_sha256": digest,
        "initial_max_abs": deltas,
        "trained_phase_weight_diff": difference,
        "min_phase_grad_norm": min_norm,
        "max_phase_grad_difference": max_gap,
        "peak_allocated_bytes": doc["peak_allocated_bytes"],
        "updates": doc["updates"],
        "refinement": doc["refinement"],
        "parameters": doc["parameters"],
        "shape": doc["shape"],
        "batch": args["batch"],
    }


@click.command()
@click.argument("parent")
@click.argument("sha256")
@click.option("--seed", default=42, type=click.IntRange(min=0, max=2**32 - 1), show_default=True)
@click.option("--imgsz", type=click.Choice(["1536", "1920"]), default="1536", show_default=True)
def main(parent, sha256, seed, imgsz):
    """仅在 GPU 空闲时使用本地可信的并集父训练 PARENT 和 SHA256。输入均为合成像素。"""
    try:
        with diagnostics_to_stderr(), TemporaryDirectory(dir=area_dir("cache")) as temp:
            result = probe(parent, sha256, seed, Path(temp), imgsz=int(imgsz))
    except (PitchsideError, OSError, RuntimeError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

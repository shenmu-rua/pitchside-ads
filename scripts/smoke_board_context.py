"""合成图检验整图语义融合的初值、冻结分支、实际更新、离线回读和原图概率。"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click
from PIL import Image

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.data.core.version import DatasetVersion
from pitchside_ads.models import board_context, board_union, dino_features
from pitchside_ads.models.card import ModelCard
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.predictor import PREDICTORS
from pitchside_ads.train.registry import TRAINERS, TrainJob
from pitchside_ads.train.trainers import board_union as loop

# 已发布的 YOLO11s-seg 初始化文件，见 docs/soccernet-training.md。
YOLO_SHA256 = "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3"


def _cases(device: str):
    """高、宽、语义高、语义宽。用独立常量核验实际通道网格和对齐方向。"""
    if device == "cpu":
        return ((False, 64, 96, 56, 84), (True, 96, 160, 56, 98))
    if not re.fullmatch(r"0|[1-9][0-9]*", device):
        raise ConfigError("设备须为 cpu 或单个显卡编号")
    return ((False, 544, 960, 476, 840), (True, 864, 1536, 504, 896))


def _inputs(trainer):
    files = trainer.input_files()
    actual = {key: hash_file(files[key]) for key in ("pretrained", "semantic")}
    if actual != {"pretrained": YOLO_SHA256, "semantic": dino_features.SHA256}:
        raise ConfigError("本地 YOLO11s-seg 或 DINOv2-S/14 预训练文件 SHA-256 不符")
    return actual


def _synthetic(seed, height, width, count):
    import numpy as np

    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        image = rng.integers(0, 100, (height, width, 3), np.uint8)
        mask = np.zeros((height, width), np.uint8)
        mask[height // 3 + i : height // 2 + i, : width * 7 // 8] = 1
        mask[:, width // 4 : width // 4 + width // 32] = 0
        image[mask > 0] += 150
        result.append((image, mask))
    return result


def _frozen_hash(reader):
    """按状态名逐张量核验，避免在显卡上再保留一份冻结模型。"""
    digest = hashlib.sha256()
    for name, value in reader.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def _initial(trainer, args, shape, device):
    import torch

    seed = args["seed"]
    with loop._seeded(seed, device):
        base = board_union.build_network(trainer.input_files()["pretrained"])
        if args["phase"]:
            board_union.expand_projection(base)
    with loop._seeded(seed, device), torch.no_grad():
        net, arch, _ = trainer.initialize(args)
        expected = board_context.DETAIL_ARCH if args["phase"] else board_context.ARCH
        local = net.local.state_dict()
        if arch != expected or not all(
            torch.equal(value, local[name]) for name, value in base.state_dict().items()
        ):
            raise ConfigError("局部分支与独立同种子对照初始化不一致")
        base.to(device).eval()
        net.to(device).eval()
        x = torch.rand(1, 3, *shape, device=device)
        last = net.adapter[-1]
        if not (last.weight == 0.25).all() or last.bias.count_nonzero():
            raise ConfigError("语义投影末层应从缩放 0.25 和零偏置开始")
        deltas = {}
        for mode in ("fp32", "bf16") if device.type == "cuda" else ("fp32",):
            # 分开 autocast 上下文，避免缓存旧权重影响临时置零后的对照。
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mode == "bf16"):
                reference = base(x)
                active = net(x)
            try:
                last.weight.zero_()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mode == "bf16"):
                    muted = net(x)
            finally:
                last.weight.fill_(0.25)
            delta = float((reference - active).abs().max())
            if not torch.equal(reference, muted) or not math.isfinite(delta) or delta <= 0:
                raise ConfigError("语义残差置零不等价或恢复后未产生有效贡献")
            deltas[mode] = {"zero_max_abs": 0.0, "active_max_abs": delta}
    return deltas


def _trace(net, optimizer, args, grid, evidence):
    """在真实 AdamW 后核对权重与梯度。不改变训练器的初始化、损失、EMA 或更新。"""
    import torch

    params = {
        "encoder": next(net.encoder.parameters()),
        "projection": net.adapter[1].weight,
        "head": net.local.detail[-1].weight,
    }
    decoder = {id(p) for p in optimizer.param_groups[1]["params"]}
    if (
        not isinstance(optimizer, torch.optim.AdamW)
        or not all(id(p) in decoder for p in net.adapter.parameters())
        or any(p.requires_grad for p in net.reader.parameters())
        or net.reader.training
        or not (net.adapter[-1].weight == 0.25).all()
    ):
        raise ConfigError("语义冻结、解码学习率分组或投影初值错误")
    previous = {k: p.detach().clone() for k, p in params.items()}
    evidence["reader_sha256"] = _frozen_hash(net.reader)

    def inspect_grid(module, inputs, output):
        dtype = torch.bfloat16 if args["amp"] == "bf16" else torch.float32
        if (
            inputs[0].shape != (args["batch"], 768, *grid)
            or inputs[0].requires_grad
            or output.dtype != dtype
        ):
            raise ConfigError("语义投影输入网格、梯度隔离或实际计算精度错误")
        evidence["forwards"] += 1

    def inspect_step(opt, positional, keyword):
        if net.reader.training or any(
            p.grad is not None or p in opt.state for p in net.reader.parameters()
        ):
            raise ConfigError("冻结语义分支意外参与了优化")
        norms = {}
        for name, value in params.items():
            grad = value.grad
            norm = float(grad.norm()) if grad is not None else 0.0
            update = float((value.detach() - previous[name]).abs().max())
            if not (0 < norm < math.inf and 0 < update < math.inf):
                raise ConfigError(f"{name} 的梯度或实际权重更新无效")
            previous[name].copy_(value.detach())
            norms[name] = norm
        evidence["grad_norms"].append(norms)
        if (
            len(evidence["grad_norms"]) == 2
            and _frozen_hash(net.reader) != evidence["reader_sha256"]
        ):
            raise ConfigError("AdamW 更新后冻结分支发生变化")

    net.adapter.register_forward_hook(inspect_grid)
    optimizer.register_step_post_hook(inspect_step)


def _probability(weights, metadata, arch, reference, device, seed, reader_hash):
    import numpy as np

    height, width = (1080, 1920) if device.type == "cuda" else (91, 157)
    image = _synthetic(seed, height, width, 1)[0][0]
    size = metadata["imgsz"]
    expected = board_union.probability_map(reference, image, size, device)
    card = ModelCard(
        ref="synthetic",
        display_name="synthetic",
        arch=arch,
        task="segment",
        classes=["board"],
        imgsz=size,
        dataset="synthetic",
        dataset_fp="synthetic",
        metrics={},
        weights={"best": weights.name},
        predictor="board-context",
    )
    predictor = PREDICTORS.get(card.predictor)(ModelEntry(card, weights.parent), device=str(device))
    load = predictor.loader

    def checked_load(*items, **kwargs):
        model, saved = load(*items, **kwargs)
        if saved != metadata:
            raise ConfigError("离线模型保存的训练参数不符")
        return model, saved

    blocked = ConfigError("离线回读不应再次读取预训练文件")
    with (
        patch.object(predictor, "loader", checked_load),
        patch.object(dino_features, "read_pretrained", side_effect=blocked),
        patch("ultralytics.nn.tasks.load_checkpoint", side_effect=blocked),
    ):
        pixels = predictor.predict_probabilities(Image.fromarray(image))
    if (
        predictor.mask_device != str(device)
        or _frozen_hash(predictor.network.reader) != reader_hash
        or pixels.shape != (height, width)
        or pixels.dtype != np.float32
        or not np.isfinite(pixels).all()
        or not 0 <= pixels.min() < pixels.max() <= 1
        or not np.array_equal(expected, pixels)
    ):
        raise ConfigError("独立权重回读后的冻结参数或原图概率与 EMA 不一致")
    return {
        "shape": list(pixels.shape),
        "min": float(pixels.min()),
        "max": float(pixels.max()),
        "max_abs": 0.0,
    }


def _exercise(trainer, seed, name, case, out):
    phase, height, width, rh, rw = case
    args = {
        **trainer.defaults(),
        "device": name,
        "amp": "fp32" if name == "cpu" else "bf16",
        "phase": phase,
        "imgsz": width,
        "seed": seed,
        "epochs": 1,
        "warmup_epochs": 0,
        "batch": 4,
    }
    device = loop._device(args)
    yaml = out / "synthetic.yaml"
    yaml.write_text("{}", encoding="utf-8")
    version = DatasetVersion("synthetic", "000000000000", out, {"settings": {"task": "segment"}})
    job = TrainJob(version, yaml, ("board",), args)
    issues = trainer.preflight(job)
    if issues:
        raise ConfigError("，".join(issues))
    actual = trainer.arguments(job)
    initial = _initial(trainer, actual, (height, width), device)
    make_optimizer, validate = loop.optimizer_for, loop._validate
    evidence = {"forwards": 0, "grad_norms": []}
    visits, rows, retained = [], [], []

    def inputs(source, part, imgsz):
        if source is not job or part not in ("train", "val") or imgsz != width:
            raise ConfigError("意外的合成输入请求")
        visits.append(part)
        return _synthetic(seed + int(part == "val"), height, width, 8 if part == "train" else 4)

    def optimizer(model, **options):
        opt = make_optimizer(model, **options)
        _trace(model, opt, actual, (rh // 14, rw // 14), evidence)
        return opt

    def capture(model, *values):
        retained.append(model)
        return validate(model, *values)

    # 真实训练循环的第二批在 AdamW 已建立状态后运行。只替换帧来源，保留实际增强。
    with (
        patch.object(loop, "load_frames", inputs),
        patch.object(loop, "optimizer_for", optimizer),
        patch.object(loop, "_validate", capture),
    ):
        result = trainer.train(job, out, rows.append)
    doc = read_json(out / "union.json")
    stats = doc["context"]
    peak = doc["peak_allocated_bytes"]
    if (
        visits != ["train", "val"]
        or len(rows) != 1
        or len(retained) != 1
        or not all(math.isfinite(v) for v in rows[0].values())
        or result.arch != board_context.context_arch(phase, True)
        or doc["arch"] != result.arch
        or doc["shape"] != [height, width]
        or stats["semantic_shape"] != [rh, rw]
        or stats["semantic_sha256"] != dino_features.SHA256
        or stats["frozen"] != dino_features.PARAMETERS
        or stats["trainable"] + stats["frozen"] != doc["parameters"]
        or (doc["updates"], stats["steps"], evidence["forwards"], len(evidence["grad_norms"]))
        != (2, 2, 2, 2)
        or (device.type == "cuda" and not (type(peak) is int and peak > 0))
        or (device.type == "cpu" and peak is not None)
    ):
        raise ConfigError("训练更新、语义网格、冻结计数或峰值显存异常")
    probability = _probability(
        result.weights, actual, result.arch, retained[0], device, seed, evidence["reader_sha256"]
    )
    return {
        "arch": result.arch,
        "shape": doc["shape"],
        "amp": args["amp"],
        "batch": args["batch"],
        "updates": doc["updates"],
        "peak_allocated_bytes": peak,
        "parameters": doc["parameters"],
        "weights_bytes": result.weights.stat().st_size,
        "initial": initial,
        "context": stats,
        "grad_norms": evidence["grad_norms"],
        "probability": probability,
    }


def probe(device: str, seed: int) -> dict:
    cases = _cases(device)
    trainer = TRAINERS.get("board-context")(fusion=True)
    digests = _inputs(trainer)
    import torch
    import ultralytics

    results = []
    for case in cases:
        with TemporaryDirectory(prefix="board-context-") as temp:
            results.append(_exercise(trainer, seed, device, case, Path(temp)))
    if _inputs(trainer) != digests:
        raise ConfigError("预训练文件在验收期间发生变化")
    return {
        "synthetic": True,
        "device": device,
        "hardware": "cpu" if device == "cpu" else torch.cuda.get_device_name(int(device)),
        "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__,
        "seed": seed,
        "pretrained_sha256": digests,
        "cases": results,
    }


@click.command()
@click.option(
    "--device", default="cpu", show_default=True, help="cpu 用小图，单卡编号用 960/1536 和 BF16。"
)
@click.option("--seed", default=42, type=click.IntRange(min=0, max=2**32 - 1), show_default=True)
def main(device, seed):
    """用本地预训练文件与合成像素检查两种融合架构，不读真实数据，不登记训练运行。"""
    try:
        with diagnostics_to_stderr():
            result = probe(device, seed)
    except (PitchsideError, OSError, RuntimeError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

"""训练可见栏面并集。只用训练副本的 train 和 val，正式校准另在原图完成。"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import append_csv_row, write_json, write_yaml
from pitchside_ads.common.paths import pretrained_dir
from pitchside_ads.models.board_union import ARCH, TASK, build_network
from pitchside_ads.train.board_data import augment, load_frames
from pitchside_ads.train.board_optim import MovingAverage, lr_multiplier, optimizer_for, union_loss
from pitchside_ads.train.registry import TRAINERS, TrainJob, TrainResult

VAL_METRICS = ("union_iou", "pixel_precision", "pixel_recall")
TRAIN_METRICS = ("seg_loss", "bce_loss", "dice_loss", "lr", "encoder_lr")
DEFAULTS = {
    "epochs": 80,
    "imgsz": 960,
    "batch": 4,
    "workers": 0,
    "seed": 42,
    "deterministic": True,
    "amp": "bf16",
    "device": "0",
    "encoder_lr": 0.00015,
    "lr": 0.001,
    "weight_decay": 0.01,
    "warmup_epochs": 3,
    "min_lr_ratio": 0.05,
    "grad_clip": 10.0,
    "positive_weight": 2.0,
    "edge_gain": 0.0,
    "radius_px": 4,
    "ema_decay": 0.99,
    "ema_ramp": 100.0,
}


def _issues(framework: dict) -> list[str]:
    problems = []
    for key in sorted(framework.keys() - DEFAULTS.keys()):
        problems.append(f"并集训练器不支持 framework.{key}")
    for key, default in DEFAULTS.items():
        value = framework.get(key)
        if isinstance(default, float):
            valid = type(value) in (int, float) and math.isfinite(value)
            if valid:
                if key in ("weight_decay", "edge_gain"):
                    valid = value >= 0
                elif key == "ema_decay":
                    valid = 0 < value < 1
                elif key == "min_lr_ratio":
                    valid = 0 < value <= 1
                else:
                    valid = value > 0
        elif key in ("seed", "warmup_epochs"):
            valid = type(value) is int and 0 <= value < 2**32
        elif key == "workers":
            valid = type(value) is int and value == 0
        elif key == "deterministic":
            valid = value is True
        elif key == "device":
            valid = isinstance(value, str) and (value == "cpu" or value.isdecimal())
        elif key == "amp":
            valid = value in ("bf16", "fp32")
        else:
            valid = type(value) is int and value > 0
        if not valid:
            problems.append(f"并集训练的 framework.{key} 无效，默认值为 {default!r}")
    if problems:
        return problems
    if framework["imgsz"] < 64:
        problems.append("并集训练的 framework.imgsz 至少为 64")
    if framework["warmup_epochs"] >= framework["epochs"]:
        problems.append("framework.warmup_epochs 必须小于训练轮数")
    if framework["device"] == "cpu" and framework["amp"] != "fp32":
        problems.append("CPU 自检请选择 framework.amp=fp32")
    return problems


def _device(args):
    import torch

    name = args["device"]
    if name == "cpu":
        return torch.device("cpu")
    index = int(name)
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ConfigError(f"找不到 CUDA 设备 {index}")
    with torch.cuda.device(index):
        if args["amp"] == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ConfigError("需要原生支持 BF16 的显卡")
    return torch.device("cuda", index)


@contextmanager
def _seeded(seed: int, device):
    """复现数据顺序和参数初始化，离开训练后恢复调用者的随机数状态和确定性选项。"""
    import cv2
    import numpy as np
    import torch

    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    threads = cv2.getNumThreads()
    original = random.getstate(), np.random.get_state()
    key = "CUBLAS_WORKSPACE_CONFIG"
    previous = os.environ.get(key)
    os.environ[key] = ":4096:8"
    try:
        with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device.index]):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            cv2.setNumThreads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            yield np.random.default_rng(seed)
    finally:
        random.setstate(original[0])
        np.random.set_state(original[1])
        cv2.setNumThreads(threads)
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.backends.cudnn.benchmark = benchmark
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _training_frames(job, args):
    if args.get("local_exposure") is not True:
        return load_frames(job, "train", args["imgsz"]), None
    from pitchside_ads.train.board_exposure import LocalExposure

    boxes = []
    frames = load_frames(job, "train", args["imgsz"], content_boxes=boxes)
    if len(boxes) != len(frames):
        raise ConfigError("局部光照训练帧与有效画幅数量不符")
    for image, target in frames:
        image.setflags(write=False)
        target.setflags(write=False)
    return frames, LocalExposure(args, boxes)


def _batches(
    frames, batch, device, rng=None, *, degrees=4.0, objective=None, exposure=None, epoch=0
):
    import numpy as np
    import torch

    order = range(len(frames)) if rng is None else rng.permutation(len(frames))
    for start in range(0, len(order), batch):
        indices = order[start : start + batch]
        items = [frames[i] for i in indices]
        if rng is not None:
            items = [
                augment(
                    image if exposure is None else exposure(image, int(i), epoch),
                    target,
                    rng,
                    degrees=degrees,
                )
                for i, (image, target) in zip(indices, items, strict=True)
            ]
        rgb, labels = zip(*items, strict=True)
        x = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).to(device)
        masks = np.stack(labels)
        y = torch.from_numpy(masks).to(device)
        aux = objective.prepare(masks, device) if objective is not None else None
        yield x.float().div_(255.0), y, aux


def _validate(model, frames, batch, device):
    """缩放图 0.5 阈值的像素指标，仅用于在同次训练中选择轮次。"""
    import torch

    counts = torch.zeros(3, dtype=torch.long, device=device)
    with torch.inference_mode():
        for x, y, _ in _batches(frames, batch, device):
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise ConfigError("验证分割输出含非有限值")
            pred, truth = logits >= 0, y.bool()
            counts += torch.stack([(pred & truth).sum(), pred.sum(), truth.sum()])
    hit, positive, target = counts.tolist()
    if target == 0:
        raise ConfigError("验证分区没有任何前景像素")
    return {
        "union_iou": hit / (positive + target - hit),
        "pixel_precision": hit / positive if positive else 0.0,
        "pixel_recall": hit / target,
    }


class UnionObjective:
    """增强后的训练掩膜可提供额外监督。验证分支不执行 prepare。"""

    def __init__(self, args):
        self.args = args

    def prepare(self, masks, device):
        return None

    def loss(self, logits, targets, aux):
        return union_loss(
            logits,
            targets,
            positive_weight=self.args["positive_weight"],
            edge_gain=self.args["edge_gain"],
            radius=self.args["radius_px"],
        )

    def evidence(self):
        return {}


@TRAINERS.register(
    "board-union",
    description="用预训练的多尺度特征直接学习单类可见栏面并集",
    requires=("ultralytics", "torch", "cv2"),
    extra="train",
    predictor="board-union",
    evidence="board_union",
    temporary_train_val=True,
)
class BoardUnionTrainer:
    def __init__(self, *, model: str = "yolo11s-seg.pt"):
        if model != "yolo11s-seg.pt":
            raise ConfigError("栏面并集训练需要本地 yolo11s-seg.pt")
        self.model = model

    def defaults(self):
        return DEFAULTS.copy()

    def input_files(self) -> dict[str, Path]:
        here = Path(__file__).resolve()
        return {
            "pretrained": pretrained_dir() / self.model,
            "decoder": here.parents[2] / "models" / "board_union.py",
            "union_train": here,
            "union_optim": here.parents[1] / "board_optim.py",
            "union_data": here.parents[1] / "board_data.py",
        }

    def check_framework(self, framework):
        return _issues(framework)

    def preflight(self, job: TrainJob) -> list[str]:
        issues = self.check_framework(job.framework)
        if job.task != TASK or job.classes != ("board",):
            issues.append("并集分割要求 segment 任务和唯一类别 board")
        if not job.data_yaml.is_file():
            issues.append(f"未找到数据配置 {job.data_yaml}")
        if not self.input_files()["pretrained"].is_file():
            issues.append(f"缺少 models/pretrained/{self.model}")
        if not issues:
            try:
                _device(job.framework)
            except ConfigError as error:
                issues.append(error.message)
        return issues

    def arguments(self, job):
        return {**job.framework, "task": TASK, "model": self.model, "optimizer": "AdamW"}

    def initialize(self, args):
        return build_network(self.input_files()["pretrained"]), ARCH, UnionObjective(args)

    def train(
        self, job: TrainJob, out: Path, on_epoch: Callable[[dict[str, Any]], None]
    ) -> TrainResult:
        issues = self.preflight(job)
        if issues:
            raise ConfigError("，".join(issues))
        args = self.arguments(job)
        device = _device(args)
        with _seeded(args["seed"], device) as rng:
            return self._fit(job, args, out, on_epoch, device, rng)

    def _fit(self, job, args, out, on_epoch, device, rng):
        import torch
        import ultralytics

        write_yaml(out / "args.yaml", args)
        frames, exposure = _training_frames(job, args)
        val = load_frames(job, "val", args["imgsz"])
        shapes = {target.shape for _, target in (*frames, *val)}
        if len(shapes) != 1:
            raise ConfigError("本实验要求训练与验证图像等比缩放后尺寸相同")
        if not any(target.any() for _, target in frames):
            raise ConfigError("训练分区没有任何前景像素")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model, arch, objective = self.initialize(args)
        model = model.to(device).train()
        ema = MovingAverage(model, decay=args["ema_decay"], ramp=args["ema_ramp"])
        optimizer = optimizer_for(
            model, lr=args["lr"], encoder_lr=args["encoder_lr"], weight_decay=args["weight_decay"]
        )
        batch, epochs = args["batch"], args["epochs"]
        steps = math.ceil(len(frames) / batch)
        total, warmup = steps * epochs, steps * args["warmup_epochs"]
        best = None
        weights = out / "weights" / "best.pt"
        weights.parent.mkdir(exist_ok=True)
        for epoch in range(1, epochs + 1):
            start = perf_counter()
            loss_sum = torch.zeros(2, device=device)
            for x, y, aux in _batches(
                frames,
                batch,
                device,
                rng,
                degrees=args.get("degrees", 4.0),
                objective=objective,
                exposure=exposure,
                epoch=epoch - 1,
            ):
                factor = lr_multiplier(ema.step + 1, total, warmup, args["min_lr_ratio"])
                optimizer.param_groups[0]["lr"] = args["encoder_lr"] * factor
                optimizer.param_groups[1]["lr"] = args["lr"] * factor
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=args["amp"] == "bf16"
                ):
                    logits = model(x)
                bce, dice = objective.loss(logits, y, aux)
                loss = bce + dice
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args["grad_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                ema.update(model)
                loss_sum += torch.stack((bce.detach(), dice.detach())) * len(x)
            metrics = _validate(ema.model, val, batch, device)
            bce_value, dice_value = (loss_sum / len(frames)).tolist()
            if not math.isfinite(bce_value + dice_value):
                raise ConfigError("训练损失含非有限值")
            if best is None or metrics["union_iou"] > best["metrics"]["union_iou"]:
                best = {"epoch": epoch, "metrics": metrics}
                state = {
                    "arch": arch,
                    "task": TASK,
                    "classes": list(job.classes),
                    "args": args,
                    **best,
                    "model": ema.model.state_dict(),
                }
                temp = weights.with_suffix(".tmp")
                torch.save(state, temp)
                temp.replace(weights)
            row = {
                "epoch": epoch,
                "seg_loss": bce_value + dice_value,
                "bce_loss": bce_value,
                "dice_loss": dice_value,
                "lr": optimizer.param_groups[1]["lr"],
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "seconds": perf_counter() - start,
                **metrics,
            }
            append_csv_row(out / "results.csv", row)
            on_epoch(row)
        write_json(
            out / "union.json",
            {
                "arch": arch,
                "peak_allocated_bytes": (
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                ),
                **objective.evidence(),
                **({"local_exposure": exposure.evidence()} if exposure is not None else {}),
                "best": best,
                "updates": ema.step,
                "device": str(device),
                "shape": list(next(iter(shapes))),
                "train": len(frames),
                "val": len(val),
                "torch": str(torch.__version__),
                "ultralytics": ultralytics.__version__,
                "parameters": sum(p.numel() for p in model.parameters()),
                "selection": "max(union_iou, -epoch)",
                "validation_threshold": 0.5,
            },
        )
        return TrainResult(weights, best["metrics"], arch, TASK, args["imgsz"])

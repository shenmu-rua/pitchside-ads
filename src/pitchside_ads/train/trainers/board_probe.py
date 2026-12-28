"""纯冻结视觉特征的栏面线性基线，共用原图掩膜、增强与逐轮验证口径。"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import append_csv_row, write_json, write_yaml
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import pretrained_dir
from pitchside_ads.models import board_probe as probe
from pitchside_ads.models import dino_features as dino
from pitchside_ads.train.board_data import load_frames
from pitchside_ads.train.board_optim import MovingAverage, lr_multiplier, union_loss
from pitchside_ads.train.registry import TRAINERS, TrainJob, TrainResult
from pitchside_ads.train.trainers.board_union import (
    DEFAULTS,
    VAL_METRICS,
    _batches,
    _device,
    _issues,
    _seeded,
    _validate,
)

# 复用同一套参数范围，未参与优化的编码器和未启用的边界项不出现在生效配置中。
_OMITTED = {k: DEFAULTS[k] for k in ("encoder_lr", "edge_gain", "radius_px")}
METRICS = (*VAL_METRICS, "seg_loss", "bce_loss", "dice_loss", "lr", "seconds")


@TRAINERS.register(
    "board-probe",
    description="冻结 DINOv2-S/14，仅训练可见栏面的线性像素分类头",
    requires=("torch", "cv2"),
    extra="train",
    predictor="board-probe",
    evidence="board_probe",
    pretrained_file=dino.FILENAME,
    temporary_train_val=True,
)
class BoardProbeTrainer:
    def __init__(self, *, model: str = dino.FILENAME):
        if model != dino.FILENAME:
            raise ConfigError(f"线性探针只接受离线预训练文件 {dino.FILENAME}")
        self.model = model

    def defaults(self):
        return {k: v for k, v in DEFAULTS.items() if k not in _OMITTED}

    def input_files(self) -> dict[str, Path]:
        here = Path(__file__).resolve()
        train, models = here.parents[1], here.parents[2] / "models"
        return {
            "pretrained": pretrained_dir() / self.model,
            "probe_train": here,
            "probe_model": models / "board_probe.py",
            "probe_features": models / "dino_features.py",
            "union_train": here.with_name("board_union.py"),
            "union_data": train / "board_data.py",
            "union_optim": train / "board_optim.py",
        }

    def check_framework(self, framework):
        issues = _issues({**framework, **_OMITTED})
        for key in sorted(framework.keys() & _OMITTED.keys()):
            issues.append(f"冻结线性基线未使用 framework.{key}")
        return issues

    def preflight(self, job: TrainJob) -> list[str]:
        issues = self.check_framework(job.framework)
        if job.task != probe.TASK or job.classes != ("board",):
            issues.append("线性探针要求 segment 任务和唯一类别 board")
        if not job.data_yaml.is_file():
            issues.append(f"未找到训练数据配置 {job.data_yaml}")
        path = self.input_files()["pretrained"]
        if not path.is_file():
            issues.append(f"缺少 models/pretrained/{self.model}")
        elif path.stat().st_size != dino.N_BYTES or hash_file(path) != dino.SHA256:
            issues.append("离线 DINOv2-S/14 权重长度或 SHA-256 不符")
        if not issues:
            try:
                _device(job.framework)
            except ConfigError as exc:
                issues.append(exc.message)
        return issues

    def train(
        self, job: TrainJob, out: Path, on_epoch: Callable[[dict[str, Any]], None]
    ) -> TrainResult:
        issues = self.preflight(job)
        if issues:
            raise ConfigError("，".join(issues))
        args = {**job.framework, **probe.identity()}
        device = _device(args)
        with _seeded(args["seed"], device) as rng:
            return self._fit(job, args, out, on_epoch, device, rng)

    def _fit(self, job, args, out, on_epoch, device, rng):
        import torch

        write_yaml(out / "args.yaml", args)
        frames, val = (load_frames(job, part, args["imgsz"]) for part in ("train", "val"))
        shapes = {mask.shape for _, mask in (*frames, *val)}
        if len(shapes) != 1:
            raise ConfigError("线性头的训练与验证图像须有相同的补边尺寸")
        if not any(mask.any() for _, mask in frames):
            raise ConfigError("训练分区没有任何前景像素")
        shape = next(iter(shapes))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        features = dino.read_pretrained(self.input_files()["pretrained"])
        model = probe.build(features).to(device).train()
        del features
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        if (trainable, frozen) != (probe.TRAINABLE, dino.PARAMETERS):
            raise ConfigError("线性头与冻结特征的参数分组不符")
        ema = MovingAverage(model.head, decay=args["ema_decay"], ramp=args["ema_ramp"])
        shadow = probe.join(model.reader, ema.model).eval()
        optimizer = torch.optim.AdamW(
            model.head.parameters(), lr=args["lr"], weight_decay=args["weight_decay"]
        )
        steps = math.ceil(len(frames) / args["batch"])
        weights = out / "weights" / "best.pt"
        weights.parent.mkdir(exist_ok=True)
        best = None
        for epoch in range(1, args["epochs"] + 1):
            start = perf_counter()
            total = torch.zeros(2, device=device)
            for x, y, _ in _batches(frames, args["batch"], device, rng, degrees=args["degrees"]):
                factor = lr_multiplier(
                    ema.step + 1,
                    steps * args["epochs"],
                    steps * args["warmup_epochs"],
                    args["min_lr_ratio"],
                )
                optimizer.param_groups[0]["lr"] = args["lr"] * factor
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=args["amp"] == "bf16"
                ):
                    logits = model(x)
                bce, dice = union_loss(
                    logits, y, positive_weight=args["positive_weight"], edge_gain=0.0, radius=4
                )
                (bce + dice).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.head.parameters(), args["grad_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                ema.update(model.head)
                total += torch.stack((bce.detach(), dice.detach())) * len(x)
            metrics = _validate(shadow, val, args["batch"], device)
            bce_loss, dice_loss = (total / len(frames)).tolist()
            if not math.isfinite(bce_loss + dice_loss):
                raise ConfigError("线性探针损失含非有限值")
            if best is None or metrics["union_iou"] > best["metrics"]["union_iou"]:
                best = {"epoch": epoch, "metrics": metrics}
                state = {
                    "arch": probe.ARCH,
                    "task": probe.TASK,
                    "classes": list(job.classes),
                    "args": args,
                    "model": shadow.state_dict(),
                    **best,
                }
                temp = weights.with_suffix(".tmp")
                torch.save(state, temp)
                temp.replace(weights)
            row = {
                "epoch": epoch,
                "seg_loss": bce_loss + dice_loss,
                "bce_loss": bce_loss,
                "dice_loss": dice_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": perf_counter() - start,
                **metrics,
            }
            append_csv_row(out / "results.csv", row)
            on_epoch(row)
        write_json(
            out / "union.json",
            {
                "arch": probe.ARCH,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
                "probe": {
                    "frozen": frozen,
                    "trainable": trainable,
                    "semantic_shape": list(dino.patch_size(*shape, probe.STRIDE)),
                    "semantic_sha256": args["semantic_sha256"],
                },
                "best": best,
                "updates": ema.step,
                "device": str(device),
                "shape": list(shape),
                "train": len(frames),
                "val": len(val),
                "torch": str(torch.__version__),
                "parameters": trainable + frozen,
                "selection": "max(union_iou, -epoch)",
                "validation_threshold": 0.5,
                "weights_sha256": hash_file(weights),
            },
        )
        return TrainResult(weights, best["metrics"], probe.ARCH, probe.TASK, args["imgsz"])

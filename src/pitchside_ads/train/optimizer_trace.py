"""记录单卡、固定批次的单类 logo OBB 训练中 AdamW 真正执行的 step。"""

from __future__ import annotations

import math
from typing import Any

from pitchside_ads.common.errors import ConfigError


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ConfigError(f"优化器记录不符，{reason}")


def _report(
    events: list[list], *, images: int, epochs: int, batch: int, close: int, nbs: int, warmup: int
) -> dict:
    """批号从 1 开始。跨越关闭拼接边界的累计更新单列，不算纯单图更新。"""
    nb = math.ceil(images / batch)
    boundary = (epochs - close) * nb
    lrs = [lr for _, lr in events]
    last = events[-1][0]
    full, partial = divmod(last, nb)
    return {
        "train_images": images,
        "epochs": epochs,
        "batch": batch,
        "nbs": nbs,
        "batches_per_epoch": nb,
        "warmup_batches": warmup,
        "batches": epochs * nb,
        "close_mosaic": close,
        "steps": len(events),
        "nonzero_lr_steps": sum(lr > 0 for lr in lrs),
        "first_lr": lrs[0],
        "first_nonzero_lr": next((lr for lr in lrs if lr > 0), None),
        "last_lr": lrs[-1],
        "lr_sum": math.fsum(lrs),
        "tail_batches": epochs * nb - last,
        "tail_images": (epochs - full) * images - partial * batch,
        "pure_single_steps": sum(prev >= boundary for prev, _ in [[0, 0.0], *events[:-1]]),
        "mixed_steps": sum(
            prev < boundary < end
            for (prev, _), (end, _) in zip([[0, 0.0], *events[:-1]], events, strict=True)
        ),
        "events": events,
    }


class OptimizerTrace:
    """只观察回调，训练结束后用 EMA 更新数与实测步数交叉核对。"""

    def __init__(self) -> None:
        self.events: list[list] = []
        self.batches = 0
        self.handle = None
        self.optimizer = None

    def attach(self, model: Any) -> None:
        model.add_callback("on_train_start", self._start)
        model.add_callback("on_train_batch_start", self._batch)

    def _start(self, trainer: Any) -> None:
        args = trainer.args
        loader = trainer.train_loader
        _require(
            self.handle is None
            and trainer.world_size <= 1
            and not trainer.start_epoch
            and not args.resume
            and not args.time
            and not args.compile
            and not trainer.scaler.is_enabled()
            and args.task == "obb"
            and trainer.data["names"] == {0: "logo"},
            "需要单设备、无断点续训、无动态缩放的固定轮次单类 logo OBB",
        )
        self.images = len(loader.dataset)
        self.nb = len(loader)
        self.batch = trainer.batch_size
        self.epochs = trainer.epochs
        self.close_mosaic = args.close_mosaic
        self.nbs = args.nbs
        self.warmup = trainer._get_warmup_iterations(self.nb)
        _require(
            not loader.drop_last
            and self.images == len(loader.sampler)
            and self.batch == loader.batch_size == args.batch
            and self.nb == math.ceil(self.images / self.batch)
            and 0 < self.close_mosaic < self.epochs
            and args.mosaic == 1.0
            and not args.rect
            and not args.mixup
            and not args.cutmix
            and not args.copy_paste,
            "每轮必须遍历全部样本且末段关闭混图",
        )
        self.optimizer = opt = trainer.optimizer
        _require(type(opt).__name__ == "AdamW", "仅支持 AdamW")
        self.groups = [
            {
                "name": group["param_group"],
                "initial_lr": float(group["initial_lr"]),
                "betas": list(group["betas"]),
                "weight_decay": float(group["weight_decay"]),
            }
            for group in opt.param_groups
        ]
        self.handle = opt.register_step_post_hook(self._after_step)

    def _batch(self, trainer: Any) -> None:
        _require(
            self.optimizer is trainer.optimizer
            and trainer.epoch == self.batches // self.nb
            and trainer.batch_size == self.batch,
            "批次、轮次或优化器在运行中发生了变化",
        )
        self.batches += 1

    def _after_step(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        lrs = [float(group["lr"]) for group in optimizer.param_groups]
        _require(
            self.batches > (self.events[-1][0] if self.events else 0)
            and len(lrs) == len(self.groups)
            and len(set(lrs)) == 1
            and math.isfinite(lrs[0])
            and lrs[0] >= 0,
            "同批重复更新或不同参数组的学习率不一致",
        )
        self.events.append([self.batches, lrs[0]])

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def evidence(self, trainer: Any) -> dict:
        self.close()
        _require(
            self.events
            and self.optimizer is trainer.optimizer
            and self.batches == self.nb * self.epochs
            and len(self.events) == trainer.ema.updates,
            "训练未完整运行或 EMA 更新计数不符",
        )
        return {
            "optimizer": type(self.optimizer).__name__,
            "groups": self.groups,
            "ema_updates": trainer.ema.updates,
            **_report(
                self.events,
                images=self.images,
                epochs=self.epochs,
                batch=self.batch,
                close=self.close_mosaic,
                nbs=self.nbs,
                warmup=self.warmup,
            ),
        }


def verify_trace(data: dict, framework: dict, *, train_images: int) -> None:
    """在没有 PyTorch 的审计环境复算锁定版的线性调度，逐批核对记录。"""
    f = framework
    epochs, batch, nbs = f["epochs"], f["batch"], f["nbs"]
    _require(
        all(type(x) is int and x > 0 for x in (train_images, epochs, batch, nbs))
        and f["optimizer"] in ("AdamW", "auto")
        and not f["cos_lr"]
        and not f.get("time")
        and not f.get("resume")
        and not f.get("compile")
        and 0 < f["close_mosaic"] < epochs
        and f["mosaic"] == 1.0
        and not any(f.get(key) for key in ("rect", "mixup", "cutmix", "copy_paste")),
        "仅适用于固定轮次、线性调度的 AdamW 实验",
    )
    if f["optimizer"] == "auto":
        _require(
            math.ceil(train_images / max(batch, nbs)) * epochs <= 10000, "超出自动 AdamW 适用范围"
        )
        lr0, beta = 0.002, 0.9
    else:
        _require(f["warmup_bias_lr"] == 0.0, "偏置预热学习率必须为零")
        lr0, beta = f["lr0"], f["momentum"]
    nb = math.ceil(train_images / batch)
    nw = round(min(f["warmup_epochs"], epochs - 1) * nb)
    nominal = max(round(nbs / batch), 1)
    decay = f["weight_decay"] * batch * nominal / nbs
    acc0 = min(nominal, nb * epochs)
    events = []
    last = -1
    for ni in range(nb * epochs):
        warm = ni / nw if nw and ni <= nw else 1.0
        acc = max(1, round(1 + (acc0 - 1) * warm))
        if ni - last >= acc:
            factor = (1 - (ni // nb) / epochs) * (1 - f["lrf"]) + f["lrf"]
            events.append([ni + 1, lr0 * factor * warm])
            last = ni
    expected = {
        "optimizer": "AdamW",
        "groups": [
            {"name": name, "initial_lr": lr0, "betas": [beta, 0.999], "weight_decay": wd}
            for name, wd in (("weight", decay), ("bn", 0.0), ("bias", 0.0))
        ],
        "ema_updates": len(events),
        **_report(
            events,
            images=train_images,
            epochs=epochs,
            batch=batch,
            close=f["close_mosaic"],
            nbs=nbs,
            warmup=nw,
        ),
    }
    _compare(data, expected, "optimizer_trace")


def _compare(got: Any, target: Any, path: str) -> None:
    _require(type(got) is type(target), path)
    if isinstance(target, dict):
        _require(got.keys() == target.keys(), path)
        for key, value in target.items():
            _compare(got[key], value, f"{path}.{key}")
    elif isinstance(target, list):
        _require(len(got) == len(target), path)
        for i, value in enumerate(target):
            _compare(got[i], value, f"{path}[{i}]")
    elif isinstance(target, float):
        _require(math.isclose(got, target, rel_tol=1e-12, abs_tol=0.0), path)
    else:
        _require(got == target, path)

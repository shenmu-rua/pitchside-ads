"""独立测试 AdamW 训练回调、反算和篡改拒绝。核心环境无需 PyTorch。"""

from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.train.optimizer_trace import OptimizerTrace, verify_trace


def _framework(small):
    return {
        "epochs": 80,
        "batch": 4,
        "nbs": 8 if small else 64,
        "optimizer": "AdamW" if small else "auto",
        "lr0": 0.00025 if small else 0.01,
        "momentum": 0.9 if small else 0.937,
        "warmup_bias_lr": 0.0 if small else 0.1,
        "warmup_epochs": 3.0,
        "weight_decay": 0.0005,
        "lrf": 0.01,
        "cos_lr": False,
        "mosaic": 1.0,
        "close_mosaic": 10,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "rect": False,
        "task": "obb",
        "time": None,
        "resume": False,
        "compile": False,
    }


class Loader:
    batch_size = 4
    sampler = dataset = range(19)
    drop_last = False

    def __len__(self):
        return 5


class AdamW:
    def __init__(self, lr0):
        self.param_groups = [
            {
                "initial_lr": lr0,
                "betas": (0.9, 0.999),
                "weight_decay": wd,
                "param_group": name,
            }
            for name, wd in (("weight", 0.0005), ("bn", 0.0), ("bias", 0.0))
        ]
        self.hook = None

    def register_step_post_hook(self, hook):
        self.hook = hook
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))

    def step(self, lr):
        for group in self.param_groups:
            group["lr"] = lr
        self.hook(self, (), {})


def _fixture(small):
    f = _framework(small)
    args = SimpleNamespace(**f)
    callbacks = {}
    trainer = SimpleNamespace(
        args=args,
        world_size=1,
        start_epoch=0,
        batch_size=4,
        epochs=80,
        scaler=SimpleNamespace(is_enabled=lambda: False),
        ema=SimpleNamespace(updates=0),
        data={"names": {0: "logo"}},
        train_loader=Loader(),
        _get_warmup_iterations=lambda nb: nb * 3,
        optimizer=AdamW(0.00025 if small else 0.002),
        add_callback=callbacks.__setitem__,
    )
    trace = OptimizerTrace()
    trace.attach(trainer)
    return trace, trainer, callbacks, f


def _observe(small):
    trace, trainer, callbacks, f = _fixture(small)
    callbacks["on_train_start"](trainer)
    positions = {*range(8), *range(9, 400, 2)} if small else set(range(0, 400, 16))
    lr0 = 0.00025 if small else 0.002
    for i in range(400):
        trainer.epoch = i // 5
        callbacks["on_train_batch_start"](trainer)
        if i in positions:
            trainer.optimizer.step(lr0 * (1 - 0.99 * trainer.epoch / 80) * min(i / 15, 1.0))
            trainer.ema.updates += 1
    evidence = trace.evidence(trainer)
    assert trainer.optimizer.hook is None
    return evidence, f


@pytest.mark.parametrize(
    ("small", "steps", "pure", "mixed", "tail", "images", "first", "last", "total"),
    [
        (False, 25, 2, 1, 15, 57, 0.00192575, 0.000119, 0.0244875),
        (True, 204, 25, 0, 0, 0, 0.00025 / 15, 0.00000559375, 0.02477035416666667),
    ],
)
def test_observe_and_verify(small, steps, pure, mixed, tail, images, first, last, total):
    evidence, framework = _observe(small)
    verify_trace(evidence, framework, train_images=19)
    assert evidence["steps"] == evidence["ema_updates"] == steps
    assert evidence["nonzero_lr_steps"] == steps - 1
    assert evidence["pure_single_steps"] == pure
    assert evidence["mixed_steps"] == mixed
    assert evidence["tail_batches"] == tail
    assert evidence["tail_images"] == images
    assert evidence["first_lr"] == 0
    assert evidence["first_nonzero_lr"] == pytest.approx(first)
    assert evidence["last_lr"] == pytest.approx(last)
    assert evidence["lr_sum"] == pytest.approx(total)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d["events"][0].__setitem__(0, True),
        lambda d: d["events"][1].__setitem__(1, 0.0),
        lambda d: d["events"][2].__setitem__(1, float("nan")),
        lambda d: d["events"].pop(),
        lambda d: d["groups"][1]["betas"].__setitem__(0, 0.937),
        lambda d: d.__setitem__("mixed_steps", 1),
        lambda d: d.__setitem__("tail_images", 1),
        lambda d: d.__setitem__("ema_updates", 204.0),
        lambda d: d.__setitem__("lr_sum", 0.0),
    ],
)
def test_reject_tampering(corrupt):
    evidence, framework = _observe(True)
    corrupt(evidence)
    with pytest.raises(ConfigError, match="优化器记录"):
        verify_trace(evidence, framework, train_images=19)


def test_reject_wrong_recipe_and_count():
    evidence, framework = _observe(True)
    for bad in ({"warmup_bias_lr": 0.1}, {"nbs": 64}, {"momentum": 0.937}, {"compile": True}):
        with pytest.raises(ConfigError):
            verify_trace(evidence, {**framework, **bad}, train_images=19)
    with pytest.raises(ConfigError):
        verify_trace(evidence, framework, train_images=20)


def test_reject_restarted_epoch_and_missing_step():
    trace, trainer, callbacks, _ = _fixture(True)
    callbacks["on_train_start"](trainer)
    trainer.epoch = 0
    for _ in range(5):
        callbacks["on_train_batch_start"](trainer)
    with pytest.raises(ConfigError):
        callbacks["on_train_batch_start"](trainer)
    with pytest.raises(ConfigError):
        trace.evidence(trainer)
    assert trainer.optimizer.hook is None


def test_reject_distinct_bias_lr_and_dynamic_scaler():
    trace, trainer, callbacks, _ = _fixture(True)
    trainer.scaler.is_enabled = lambda: True
    with pytest.raises(ConfigError):
        callbacks["on_train_start"](trainer)
    trainer.scaler.is_enabled = lambda: False
    callbacks["on_train_start"](trainer)
    trainer.epoch = 0
    callbacks["on_train_batch_start"](trainer)
    for group in trainer.optimizer.param_groups:
        group["lr"] = 0.1 if group["param_group"] == "bias" else 0.0
    with pytest.raises(ConfigError):
        trainer.optimizer.hook(trainer.optimizer, (), {})
    trace.close()

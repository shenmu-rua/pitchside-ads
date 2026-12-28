"""显式合成验收。只读本地 DINOv2 权重，用临时随机图和轮廓做两次更新及概率回读。"""

from __future__ import annotations

import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import click
from PIL import Image

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json, write_yaml
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.data.core.manifest import SPLIT, write_split
from pitchside_ads.data.core.model import Split
from pitchside_ads.data.core.version import DatasetVersion
from pitchside_ads.models import board_probe as probe
from pitchside_ads.models import dino_features as dino
from pitchside_ads.models.board_union import probability_map
from pitchside_ads.models.card import ModelCard
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.predictor import load_predictor
from pitchside_ads.train.registry import TRAINERS, TrainJob
from pitchside_ads.train.trainers import board_probe as loop


def _job(folder, shape, args):
    import numpy as np

    height, width = shape
    rng = np.random.default_rng(args["seed"])
    parts = {}
    for part, count in (("train", 8), ("val", 4)):
        images, labels = folder / part / "images", folder / part / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        for i in range(count):
            name = f"{part}-{i}"
            parts[name + ".png"] = part
            rgb = rng.integers(0, 100, (height, width, 3), dtype=np.uint8)
            line = ""
            if i % 4:
                rgb[height // 4 : height // 2, : width * 7 // 8] += 150
                line = "0 0 0.25 0.875 0.25 0.875 0.5 0 0.5\n"
            Image.fromarray(rgb).save(images / (name + ".png"))
            (labels / (name + ".txt")).write_text(line, encoding="utf-8")
    write_split(folder / SPLIT, Split("manual", {}, parts))
    write_yaml(folder / "data.yaml", {"names": ["board"]})
    version = DatasetVersion("synthetic", "000000000000", folder, {"settings": {"task": "segment"}})
    return TrainJob(version, folder / "data.yaml", ("board",), args)


def _exercise(trainer, job, shape, out):
    import numpy as np
    import torch

    rows, norms = [], []
    initial, trained, validation = [], [], []
    build, validate = probe.build, loop._validate

    def capture(features):
        model = build(features)
        initial.append(model.head.weight.detach().clone())
        model.head.weight.register_hook(lambda grad: norms.append(float(grad.float().norm())))
        trained.append(model)
        return model

    def track(model, *args):
        validation.append(model)
        return validate(model, *args)

    with patch.object(probe, "build", capture), patch.object(loop, "_validate", track):
        result = trainer.train(job, out, rows.append)
    doc = read_json(out / "union.json")
    peak = doc["peak_allocated_bytes"]
    if (
        len(rows) != 1
        or len(trained) != 1
        or len(validation) != 1
        or len(norms) != 2
        or any(not math.isfinite(n) or n <= 0 for n in norms)
        or not all(math.isfinite(v) for v in rows[0].values())
        or doc["updates"] != 2
        or doc["shape"] != list(shape)
        or doc["probe"]["semantic_shape"] != ([56, 84] if doc["device"] == "cpu" else [476, 840])
        or doc["probe"]["trainable"] != probe.TRAINABLE
        or doc["probe"]["frozen"] != dino.PARAMETERS
        or (doc["device"] == "cpu" and peak is not None)
        or (doc["device"] != "cpu" and not (type(peak) is int and peak > 0))
    ):
        raise ConfigError("合成输入网格、梯度、更新次数、参数量或显存记录不符")
    if torch.equal(initial[0], trained[0].head.weight.detach().cpu()):
        raise ConfigError("合成训练没有更新线性头")
    original = dino.read_pretrained(trainer.input_files()["pretrained"])
    reader = trained[0].reader
    if reader.training or any(p.requires_grad or p.grad is not None for p in reader.parameters()):
        raise ConfigError("冻结分支收到梯度或进入训练模式")
    card = ModelCard(
        ref="synthetic",
        display_name="synthetic",
        arch=result.arch,
        task=result.task,
        classes=["board"],
        imgsz=result.imgsz,
        dataset="synthetic",
        dataset_fp="synthetic",
        metrics=result.metrics,
        weights={"best": result.weights.name},
        predictor="board-probe",
        simulated=True,
    )
    device = doc["device"]
    image = np.random.default_rng(75).integers(0, 256, (91, 157, 3), dtype=np.uint8)
    expected = probability_map(validation[0], image, result.imgsz, device)
    with patch.object(dino, "read_pretrained", side_effect=ConfigError("回读不应加载预训练文件")):
        runner = load_predictor(ModelEntry(card, result.weights.parent), device=device)
        actual = runner.predict_probabilities(Image.fromarray(image))
    for net in (reader, runner.network.reader):
        current = net.state_dict()
        if original.keys() != current.keys() or any(
            not torch.equal(current[k].detach().cpu(), t) for k, t in original.items()
        ):
            raise ConfigError("冻结特征参数在训练或回读期间发生改变")
    if (
        actual.shape != image.shape[:2]
        or actual.dtype != np.float32
        or not np.isfinite(actual).all()
        or not (0 <= actual.min() < actual.max() <= 1)
        or not np.array_equal(actual, expected)
    ):
        raise ConfigError("合成原图概率范围异常或离线回读不一致")
    return {
        "synthetic": True,
        "device": device,
        "seed": job.framework["seed"],
        "arch": result.arch,
        "amp": job.framework["amp"],
        "batch": job.framework["batch"],
        "shape": list(shape),
        "updates": doc["updates"],
        "peak_allocated_bytes": peak,
        "weights_bytes": result.weights.stat().st_size,
        "probe": doc["probe"],
        "head_changed": True,
        "head_grad_norms": norms,
        "frozen_unchanged": True,
        "probability_max_abs": float(np.max(np.abs(expected - actual))),
        "torch": doc["torch"],
    }


def exercise(device: str, seed: int):
    if device != "cpu" and not re.fullmatch("0|[1-9][0-9]*", device):
        raise ConfigError("设备须为 cpu 或单个显卡编号")
    trainer = TRAINERS.get("board-probe")()
    source = trainer.input_files()["pretrained"]
    if (
        not source.is_file()
        or source.stat().st_size != dino.N_BYTES
        or hash_file(source) != dino.SHA256
    ):
        raise ConfigError("缺少经核对的本地 DINOv2-S/14 权重")
    shape = (64, 96) if device == "cpu" else (544, 960)
    args = {
        **trainer.defaults(),
        "seed": seed,
        "device": device,
        "imgsz": shape[1],
        "amp": "fp32" if device == "cpu" else "bf16",
        "epochs": 1,
        "warmup_epochs": 0,
        "batch": 4,
    }
    with TemporaryDirectory(prefix="board-probe-") as temp:
        folder = Path(temp)
        result = _exercise(trainer, _job(folder, shape, args), shape, folder)
    if hash_file(source) != dino.SHA256:
        raise ConfigError("合成验收前后预训练来源发生改变")
    return result


@click.command()
@click.option("--device", required=True, help="cpu 或单个显卡编号。")
@click.option("--seed", type=click.IntRange(0, 2**32 - 1), default=42, show_default=True)
def main(device, seed):
    """用合成输入核对线性栏面基线，不访问发布数据或正式运行记录。"""
    try:
        with diagnostics_to_stderr():
            result = exercise(device, seed)
    except (PitchsideError, OSError, ImportError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

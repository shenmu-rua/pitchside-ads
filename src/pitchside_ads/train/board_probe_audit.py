"""只读审核独立线性头。仅明确要求可信回读时才加载 PyTorch 和训练权重。"""

from __future__ import annotations

import math
import re

from pitchside_ads.common.fileio import read_csv, read_json
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.models import board_probe as probe
from pitchside_ads.models import dino_features as dino
from pitchside_ads.train.board_optim import lr_multiplier
from pitchside_ads.train.trainers.board_probe import BoardProbeTrainer
from pitchside_ads.train.trainers.board_union import VAL_METRICS


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _trusted(entry, args, doc, pretrained):
    import torch

    network, restored, best = probe.load_checkpoint(
        entry.weights, "cpu", expected_arch=entry.card.arch
    )
    _check(canonical_json(restored) == canonical_json(args), "探针张量归档中的参数不符")
    original = dino.read_pretrained(pretrained)
    reader = network.reader.state_dict()
    _check(
        original.keys() == reader.keys()
        and all(torch.equal(value, reader[key]) for key, value in original.items())
        and all(not p.requires_grad for p in network.reader.parameters())
        and sum(p.numel() for p in network.head.parameters()) == probe.TRAINABLE,
        "冻结张量与离线 DINOv2 原文件不同，或线性头参数量错误",
    )
    _check(
        canonical_json(best) == canonical_json(doc["best"])
        and hash_file(entry.weights) == doc["weights_sha256"],
        "探针权重轮次、指标或摘要不符",
    )
    return {**args, "epoch": best["epoch"], "frozen_checked": True}


def verify_probe(entry, config, args, inputs, counts, *, epochs: int, trusted: bool) -> dict:
    """调用方先核对平台、框架、追踪三份逐轮指标，再传入核实的实际轮数。"""
    trainer = BoardProbeTrainer()
    files = trainer.input_files()
    card, framework = entry.card, config["framework"]
    _check(
        not trainer.check_framework(framework)
        and config["trainer"]["name"] == "board-probe"
        and config["trainer"]["params"] in ({}, {"model": dino.FILENAME})
        and canonical_json(args) == canonical_json({**framework, **probe.identity()})
        and card.task == probe.TASK
        and card.arch == probe.ARCH
        and card.classes == ["board"]
        and card.predictor == "board-probe"
        and card.imgsz == args["imgsz"]
        and set(card.metrics) == set(VAL_METRICS)
        and epochs == args["epochs"],
        "独立探针的模型卡、预训练或生效配置不符",
    )
    sources = {name: inputs[name + "_sha256"] for name in files if name != "pretrained"}
    _check(
        all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in sources.values())
        and inputs["pretrained_sha256"] == dino.SHA256
        and files["pretrained"].stat().st_size == dino.N_BYTES,
        "探针的源码摘要或唯一预训练来源不符",
    )
    root = entry.dir / "framework"
    raw = read_csv(root / "results.csv")
    steps = math.ceil(counts["train"] / args["batch"])
    _check(steps > 0 and len(raw) == epochs, "探针没有完整训练记录")
    for epoch, row in enumerate(raw, 1):
        rate = args["lr"] * lr_multiplier(
            epoch * steps, epochs * steps, args["warmup_epochs"] * steps, args["min_lr_ratio"]
        )
        _check(
            int(row["epoch"]) == epoch
            and float(row["lr"]) == rate
            and math.isclose(
                float(row["seg_loss"]), float(row["bce_loss"]) + float(row["dice_loss"])
            )
            and not row.get("encoder_lr"),
            "线性头的学习率、轮次或损失分量不符",
        )
    best = max(raw, key=lambda row: float(row["union_iou"]))
    metrics = {k: float(best[k]) for k in VAL_METRICS}
    doc = read_json(root / "union.json")
    shape, peak, torch_version = doc["shape"], doc["peak_allocated_bytes"], doc["torch"]
    cpu = args["device"] == "cpu"
    _check(
        isinstance(shape, list)
        and len(shape) == 2
        and all(type(n) is int and n > 0 and n % 32 == 0 for n in shape)
        and max(shape) == math.ceil(args["imgsz"] / 32) * 32
        and isinstance(torch_version, str)
        and torch_version.strip()
        and ((cpu and peak is None) or (not cpu and type(peak) is int and peak > 0)),
        "探针补边尺寸、框架版本或显存峰值不符",
    )
    expected = {
        "arch": probe.ARCH,
        "peak_allocated_bytes": peak,
        "probe": {
            "frozen": dino.PARAMETERS,
            "trainable": probe.TRAINABLE,
            "semantic_shape": list(dino.patch_size(*shape, probe.STRIDE)),
            "semantic_sha256": dino.SHA256,
        },
        "best": {"epoch": int(best["epoch"]), "metrics": metrics},
        "updates": steps * epochs,
        "device": "cpu" if cpu else f"cuda:{int(args['device'])}",
        "shape": shape,
        "train": counts["train"],
        "val": counts["val"],
        "torch": torch_version,
        "parameters": probe.TRAINABLE + dino.PARAMETERS,
        "selection": "max(union_iou, -epoch)",
        "validation_threshold": 0.5,
        "weights_sha256": hash_file(entry.weights),
    }
    _check(
        canonical_json(doc) == canonical_json(expected)
        and canonical_json(metrics) == canonical_json(card.metrics),
        "探针最优轮次、验证指标、参数量、权重摘要或训练记录不符",
    )
    return {
        "epochs": epochs,
        "framework": args,
        "union": doc,
        "sources": sources,
        "checkpoint": _trusted(entry, args, doc, files["pretrained"]) if trusted else None,
    }

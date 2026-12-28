"""标志原型初始化证据核验，不导入 PyTorch 或 Ultralytics。"""

import math

from pitchside_ads.common.fileio import read_json

# 训练副本只含 19 对 PNG、四角标注。摘要由有序相对路径、原图 SHA、标签 SHA 生成。
VERSION = "football-logo-ee@2f4c5d36ca44"
TRAIN_FP = "fp1:sha256:aa634a2a5d6693dd284f3c2c2b16c153a9d87dea5c75bd91347487154ef81848"
PRETRAINED = "43fa63102922e0701501241b307420d24fc55e080816888b18bf8c6f96b1a45a"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha256(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_prototype(folder, config, inputs, args, *, train_images):
    key = "logo_prototype_sha256"
    path = folder / "framework" / "logo_prototype.json"
    params = config["trainer"]["params"]
    enabled = params.get("logo_prototype", False)
    if enabled is False:
        _check(not path.exists() and key not in inputs, "存在未启用的原型初始化证据")
        return None
    _check(
        enabled is True
        and config["dataset"] == VERSION
        and params.get("model") == "yolo11s-obb.pt"
        and args.get("task") == "obb"
        and args.get("pretrained") is True
        and not args.get("resume")
        and args.get("fraction") == 1.0
        and args.get("imgsz") == config["framework"]["imgsz"] == 960
        and args.get("batch") == config["framework"]["batch"] == 4
        and train_images == 19
        and _sha256(inputs.get(key))
        and inputs.get("pretrained_sha256") == PRETRAINED
        and path.is_file(),
        "原型初始化缺少指定的训练版本、配方、源码或预训练权重",
    )
    data = read_json(path)
    counts = (
        "train_images",
        "train_boxes",
        "covered_boxes",
        "imgsz",
        "batch",
        "forward_batches",
        "backward_batches",
        "optimizer_steps",
        "parameters",
    )
    fields = {
        "method",
        "device",
        "pretrained_sha256",
        "train_fingerprint",
        "seconds",
        "levels",
        *counts,
    }
    _check(
        isinstance(data, dict)
        and set(data) == fields
        and data["method"] == "tal-mean-contrast-v1"
        and data["device"] == "cpu"
        and data["pretrained_sha256"] == PRETRAINED
        and data["train_fingerprint"] == TRAIN_FP
        and all(type(data[k]) is int for k in counts)
        and data["train_images"] == train_images
        and data["train_boxes"] == data["covered_boxes"] == 69
        and data["imgsz"] == args["imgsz"]
        and data["batch"] == args["batch"]
        and data["forward_batches"] == math.ceil(train_images / data["batch"])
        and data["backward_batches"] == data["optimizer_steps"] == 0
        and data["parameters"] == 387
        and type(data["seconds"]) is float
        and 0 < data["seconds"] < math.inf
        and isinstance(data["levels"], list)
        and len(data["levels"]) == 3,
        "原型初始化的输入、目标覆盖、耗时或计算量不符",
    )
    integers = ("stride", "locations", "positive", "covered_boxes", "parameters")
    real = (
        "quality_sum",
        "before_l2",
        "after_l2",
        "delta_l2",
        "before_bias",
        "after_bias",
        "bias_shift",
        "contrast_l2",
        "support_logit_gap",
    )
    hashes = ("before_sha256", "after_sha256")
    digests = set()
    for s, row in zip((8, 16, 32), data["levels"], strict=True):
        _check(
            isinstance(row, dict)
            and set(row) == set(integers + real + hashes)
            and all(type(row[k]) is int for k in integers)
            and all(type(row[k]) is float and math.isfinite(row[k]) for k in real)
            and all(_sha256(row[k]) for k in hashes),
            "原型初始化三层字段类型不符",
        )
        digests.update(row[k] for k in hashes)
        length = row["contrast_l2"]
        _check(
            row["stride"] == s
            and row["parameters"] == 129
            and row["locations"] == train_images * (data["imgsz"] // s) ** 2
            and 0 < row["covered_boxes"] <= min(data["covered_boxes"], row["positive"])
            and 0 < row["quality_sum"] <= row["positive"] <= row["locations"]
            and row["before_l2"] > 0
            and row["delta_l2"] > 0
            and length > 0
            and math.isclose(row["before_bias"], math.log(5 / (640 / s) ** 2), abs_tol=1e-6)
            and math.isclose(
                row["bias_shift"], row["after_bias"] - row["before_bias"], abs_tol=1e-6
            )
            and math.isclose(row["after_l2"], 1 / max(length, math.sqrt(3)), rel_tol=1e-6)
            and math.isclose(
                row["support_logit_gap"], min(1.0, length / math.sqrt(3)), rel_tol=1e-6
            )
            and abs(row["before_l2"] - row["after_l2"]) - 1e-6
            <= row["delta_l2"]
            <= row["before_l2"] + row["after_l2"] + 1e-6,
            "原型初始化的支持特征、层级覆盖或投影差异不符",
        )
    _check(
        len(digests) == 6
        and sum(x["covered_boxes"] for x in data["levels"]) >= data["covered_boxes"],
        "原型初始化的三层摘要重复或目标覆盖不足",
    )
    return {**data, "source_sha256": inputs[key]}

"""只读回查足球训练、发布版本和本地 MLflow，向标准输出写一行 JSON。

用法：uv run --no-sync python scripts/verify_training.py 数据集/train/运行编号
核对训练证据，默认不加载模型，不对测试集推理，不修改别名和阈值。
"""

import json
import math
from pathlib import Path

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.fileio import read_csv, read_json, read_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import area_dir, pretrained_dir, run_dir
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.data.core.model import PARTS
from pitchside_ads.data.core.version import find_version, verify_version
from pitchside_ads.models.card import MODEL_JSON, read_card
from pitchside_ads.models.catalog import ModelEntry, verify_weights
from pitchside_ads.train.metrics import METRICS_CSV, read_metrics
from pitchside_ads.train.prototype_audit import verify_prototype
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.tracking import MLFLOW_DB, _flatten
from pitchside_ads.train.trainers.yolo import METRIC_KEYS, valid_logo_validation


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _client():
    from mlflow import MlflowClient

    db = area_dir("mlflow") / MLFLOW_DB
    _check(db.is_file(), "工作区缺少 MLflow 数据库")
    # 使用 SQLite URI 的只读模式，避免 MLflow 在缺表时初始化或迁移原库。
    return MlflowClient(tracking_uri=f"sqlite+pysqlite:///{db.as_uri()}?mode=ro&uri=true")


def _check_artifacts(folder, client, remote):
    run_id = remote.info.run_id
    archive = area_dir("mlflow") / "artifacts" / run_id / "artifacts"
    _check(remote.info.artifact_uri.rstrip("/") == archive.as_uri(), "MLflow 产物目录不符")
    paths = {a.path for a in client.list_artifacts(run_id) if not a.is_dir}
    files = (CONFIG_FILE, METRICS_CSV, MODEL_JSON)
    _check(paths.issuperset(files), "MLflow 缺少配置、指标或模型卡")
    for name in (CONFIG_FILE, METRICS_CSV):
        _check(hash_file(folder / name) == hash_file(archive / name), f"MLflow {name} 内容不符")
    # 训练后可通过平台追加别名、验证集阈值和导出记录。归档快照须保持训练结束时的值。
    snapshot = read_json(folder / MODEL_JSON)
    snapshot.update(aliases=[], thresholds={}, thresholds_from="", exports=[])
    _check(snapshot == read_json(archive / MODEL_JSON), "MLflow model.json 训练快照不符")
    return list(files)


def _check_tracking(info, config, client):
    run_id = info["mlflow_run"]
    remote = client.get_run(run_id)
    _check(remote.info.run_id == run_id and remote.info.status == "FINISHED", "MLflow 未完成")
    experiment = client.get_experiment(remote.info.experiment_id)
    _check(experiment.name == config["tracking"]["experiment"], "MLflow 实验名不符")
    expected = {"ref": info["ref"], "command": info["command"], **info["inputs"], **info["code"]}
    # 旧训练记录使用当时的命令名作为标签前缀。整条记录只能使用同一个前缀。
    prefix = "pitchside"
    if info.get("env") and "pitchside_ads" not in info["env"]:
        cli, _, args = info["command"].partition(" ")
        if cli.isidentifier() and args.startswith(("train run ", "train rerun ")):
            prefix = cli
    for k, v in expected.items():
        if v is not None:
            tag = f"{prefix}.{k}"
            _check(remote.data.tags.get(tag) == str(v), f"MLflow 标签 {tag} 不符")
    for k, v in _flatten(config).items():
        _check(remote.data.params.get(k) == str(v)[:500], f"MLflow 参数 {k} 不符")
    return remote


def _check_epochs(folder, client, card, framework, *, columns=None, bounded=None):
    rows = read_metrics(folder / METRICS_CSV)
    raw = read_csv(folder / "framework" / "results.csv")
    _check(rows and len(rows) == len(raw), "平台与训练框架的记录轮数不符或为空")
    # 早停后以框架实际训练轮数为准，最终 best.pt 复验不应另占一轮。
    patience = framework.get("patience") or 0
    if not framework.get("time"):
        n = framework["epochs"]
        _check(len(rows) == n or 0 < patience < len(rows) < n, "实际轮数与训练配方不符")
    for i, (row, original) in enumerate(zip(rows, raw, strict=True), 1):
        _check(row["epoch"] == i == float(original["epoch"]), f"第 {i} 轮编号不符")
    metrics = columns or {
        k: v for k, v in METRIC_KEYS.items() if card.task == "segment" or "(M)" not in v
    }
    bounded = metrics.keys() if bounded is None else bounded
    for key, column in metrics.items():
        if key in bounded:
            _check(0 <= card.metrics[key] <= 1, f"模型卡 {key} 无效")
        history = client.get_metric_history(card.mlflow_run, key.replace("-", "_"))
        _check(len(history) == len(rows), f"MLflow {key} 记录轮数不符")
        for item in sorted(history, key=lambda m: m.step):
            i = item.step
            _check(1 <= i <= len(rows), f"MLflow {key} 步数越界")
            value = item.value
            # 平台 CSV 四舍五入至六位小数，框架 results.csv 使用有效数字。
            _check(
                math.isfinite(value)
                and value >= 0
                and (key not in bounded or value <= 1)
                and rows[i - 1][key] == round(value, 6)
                and (
                    value == float(raw[i - 1][column])
                    if columns is not None
                    else math.isclose(value, float(raw[i - 1][column]), rel_tol=5e-5, abs_tol=5e-7)
                ),
                f"第 {i} 轮 {key} 在 MLflow 与两份 CSV 中不一致",
            )
        _check(len({item.step for item in history}) == len(rows), f"MLflow {key} 步数重复")
    return len(rows)


def _check_runtime(framework, args, task):
    """核对比较实验的固定因素，尤其防止首轮显存不足时框架自动减小批次。"""
    keys = ["epochs", "imgsz", "batch", "workers", "seed", "deterministic", "amp", "cache"]
    if task == "segment":
        keys.extend(["mask_ratio", "overlap_mask"])
    for key in keys:
        _check(
            key in framework
            and key in args
            and type(framework[key]) is type(args[key])
            and framework[key] == args[key],
            f"框架 {key} 与生效配方不一致",
        )
    return {key: args[key] for key in keys}


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _check_boundary(folder, config, inputs, args):
    """训练损失只在内存中替换，另查回调计数、源码摘要和监督网格尺寸。"""
    from pitchside_ads.train.board_boundary import BoundarySpec

    params = config["trainer"]["params"]
    spec = BoundarySpec(**{k: params[k] for k in BoundarySpec.__annotations__ if k in params})
    evidence = folder / "framework" / "boundary.json"
    if not spec.enabled:
        _check(not evidence.exists() and "board_boundary_sha256" not in inputs, "未启用的边界实验")
        return None
    data = read_json(evidence)
    count = data["active_batches"]
    _check(
        args["task"] == "segment"
        and data["spec"] == vars(spec)
        and data["mask_ratio"] == args["mask_ratio"]
        and data["grid"] == list(spec.grid(args["mask_ratio"]))
        and type(count) is int
        and count > 0
        and isinstance(data["ultralytics"], str)
        and data["ultralytics"]
        and _sha256(inputs.get("board_boundary_sha256")),
        "边界加权参数、源码或生效批数不符",
    )
    return {**data, "source_sha256": inputs["board_boundary_sha256"]}


def _check_optimizer(folder, config, inputs, args, *, train_images):
    """旧配方不追认 step。新配方按训练样本数重建应有序列，核对完整记录。"""
    from pitchside_ads.train.optimizer_trace import verify_trace

    path = folder / "framework" / "optimizer_trace.json"
    key = "optimizer_trace_sha256"
    enabled = config["trainer"]["params"].get("optimizer_trace", False)
    if not enabled:
        _check(not path.exists() and key not in inputs, "未启用的优化器记录")
        return None
    _check(
        enabled is True and args.get("task") == "obb" and _sha256(inputs.get(key)),
        "优化器记录缺少源码摘要或任务不符",
    )
    framework = config["framework"]
    _check(
        valid_logo_validation(framework) and valid_logo_validation(args),
        "标志对照的存档和实际参数均需 split=val、val=True 和 fraction=1.0",
    )
    for k in (
        "optimizer",
        "nbs",
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "warmup_bias_lr",
        "cos_lr",
        "compile",
    ):
        _check(
            k in args and type(args[k]) is type(framework[k]) and args[k] == framework[k],
            f"优化器参数 {k} 不符",
        )
    data = read_json(path)
    verify_trace(data, framework, train_images=train_images)
    return {**{k: v for k, v in data.items() if k != "events"}, "source_sha256": inputs[key]}


def _check_logo(folder, config, inputs, args, *, train_images):
    """核对普通旋转与长条拼接的几何参数，避免把原始增强误记成对照组。"""
    enabled = config["trainer"]["params"].get("logo_strip", False)
    evidence = folder / "framework" / "logo_strip.json"
    if args.get("task") == "obb":
        for key in (
            "degrees",
            "mosaic",
            "close_mosaic",
            "rect",
            "scale",
            "translate",
            "flipud",
            "fliplr",
            "shear",
            "perspective",
            "mixup",
            "cutmix",
            "copy_paste",
        ):
            _check(args[key] == config["framework"][key], f"标志增强参数 {key} 不一致")
    if not enabled:
        _check(not evidence.exists() and "logo_strip_sha256" not in inputs, "未启用的长条拼接实验")
        return None
    data = read_json(evidence)
    phases = data.get("phases")
    keys = ("outputs", "stacked", "boxes", "filtered")
    _check(
        isinstance(phases, list)
        and phases
        and type(data.get("stages")) is int
        and data["stages"] == len(phases)
        and all(
            isinstance(p, dict)
            and all(type(p.get(k)) is int and p[k] >= 0 for k in keys)
            and p["stacked"] <= p["outputs"]
            for p in phases
        )
        and all(type(data.get(k)) is int and data[k] == sum(p[k] for p in phases) for k in keys),
        "长条拼接阶段明细与累计数不符",
    )
    # 单设备、无丢弃尾批的固定配方。每个训练样本每轮只作为主图出现一次。
    epochs, close = args["epochs"], args["close_mosaic"]
    if args["mosaic"] == 1 and 0 < close < epochs and not args.get("compile"):
        early = train_images * (epochs - close)
        _check(
            [(p["outputs"], p["stacked"]) for p in phases]
            == [(early, early), (train_images * close, 0)],
            "长条拼接阶段的样本数或实际拼接数不符合配方",
        )
    _check(
        args["task"] == "obb"
        and args["workers"] == 0
        and data["outputs"] >= data["stacked"] > 0
        and data["boxes"] > 0
        and data["filtered"] == 0
        and math.isfinite(data["min_margin"])
        and math.isfinite(data["min_side"])
        and data["min_margin"] >= 8
        and data["min_side"] >= 2
        and data["margin_px"] == 8
        and data["gap_px"] == 16
        and _sha256(inputs.get("logo_strip_sha256")),
        "长条拼接未生效或存在出界、过滤及参数错误",
    )
    return {**data, "source_sha256": inputs["logo_strip_sha256"]}


def _check_window(folder, config, inputs, args, strip):
    """子窗只允许裁补充图，分别核对主图、完整保留框和主动排除框。"""
    key = "logo_window_sha256"
    path = folder / "framework" / "logo_window.json"
    enabled = config["trainer"]["params"].get("logo_window", False)
    if enabled is False:
        _check(not path.exists() and key not in inputs, "未启用的附图子窗")
        return None
    _check(
        enabled is True
        and strip is not None
        and strip["stages"] == 2
        and _sha256(inputs.get(key))
        and args["mosaic"] == 1.0
        and 0 < args["close_mosaic"] < args["epochs"]
        and not any(args.get(k) for k in ("compile", "resume", "time")),
        "附图子窗缺少长条拼接、固定轮次或源码摘要",
    )
    data = read_json(path)
    counts = (
        "seed",
        "guard_px",
        "seen",
        "eligible",
        "applied",
        "left",
        "right",
        "input_boxes",
        "kept_boxes",
        "excluded_boxes",
        "train_boxes",
        "single_donors",
    )
    values = (
        "probability",
        "min_guard_px",
        "min_zoom",
        "max_zoom",
        "applied_per_eligible",
        "applied_per_donor",
    )
    _check(
        isinstance(data, dict)
        and set(data) == set(counts + values)
        and all(type(data[k]) is int and data[k] >= 0 for k in counts)
        and all(type(data[k]) is float and math.isfinite(data[k]) for k in values),
        "附图子窗字段或类型不符",
    )
    early, last = strip["phases"]
    close = args["close_mosaic"]
    _check(
        data["seed"] == args["seed"]
        and data["guard_px"] == 2 <= data["min_guard_px"]
        and 1.5 <= data["min_zoom"] <= data["max_zoom"] <= 3.0
        and data["probability"] == 0.5
        and 0 < data["applied"] <= data["eligible"] <= data["seen"] == 3 * early["stacked"]
        and data["left"] + data["right"] == data["applied"]
        and data["applied_per_eligible"] == data["applied"] / data["eligible"]
        and data["applied_per_donor"] == data["applied"] / data["seen"]
        and data["input_boxes"] == data["kept_boxes"] + data["excluded_boxes"]
        and min(data["kept_boxes"], data["excluded_boxes"]) >= data["applied"]
        and data["input_boxes"] >= data["eligible"] * 2
        and data["train_boxes"] > 0
        and data["train_boxes"] * (args["epochs"] - close) + data["kept_boxes"] == early["boxes"]
        and data["train_boxes"] * close == last["boxes"]
        and data["single_donors"] == last["stacked"] == 0,
        "附图子窗计数、边距、概率或两阶段标志数不符",
    )
    return {**data, "source_sha256": inputs[key]}


def _checkpoint(entry, framework):
    """仅对由本地训练产生且来源可信的权重显式启用。默认核验不反序列化权重。"""
    from ultralytics import YOLO

    model = YOLO(str(entry.weights))
    _check(
        model.task == entry.card.task and model.names == dict(enumerate(entry.card.classes)),
        "权重中的任务或类别顺序与模型卡不符",
    )
    args = model.ckpt["train_args"]
    fixed = _check_runtime(framework, args, entry.card.task)
    return {
        **fixed,
        "optimizer": args["optimizer"],
        "lr0": args["lr0"],
        "warmup_bias_lr": args["warmup_bias_lr"],
        "ultralytics": model.ckpt["version"],
    }


def _instance_evidence(entry, config, args, inputs, counts, client, trusted):
    framework = config["framework"]
    card, folder = entry.card, entry.dir
    strip = _check_logo(folder, config, inputs, args, train_images=counts["train"])
    return {
        "framework": _check_runtime(framework, args, card.task),
        "boundary": _check_boundary(folder, config, inputs, args),
        "logo_strip": strip,
        "logo_window": _check_window(folder, config, inputs, args, strip),
        "logo_prototype": verify_prototype(
            folder, config, inputs, args, train_images=counts["train"]
        ),
        "optimizer_trace": _check_optimizer(
            folder, config, inputs, args, train_images=counts["train"]
        ),
        "epochs": _check_epochs(folder, client, card, framework),
        "checkpoint": _checkpoint(entry, framework) if trusted else None,
    }


def _check_union_shape(shape, imgsz, samples, split):
    """从清单中的显示尺寸独立还原高宽。训练和验证共用一个补边尺寸。"""
    expected = set(split.ids("train")) | set(split.ids("val"))
    seen = set()
    for sample in samples:
        if sample.id not in expected:
            continue
        h, w = sample.height, sample.width
        _check(h > 0 and w > 0 and sample.id not in seen, "训练或验证清单的尺寸或标识无效")
        scale = imgsz / max(h, w)
        padded = [32 * math.ceil(max(1, round(side * scale)) / 32) for side in (h, w)]
        _check(
            shape == padded and all(type(n) is int for n in shape),
            f"并集训练补边尺寸与发布清单不符，期望 {padded}，实际 {shape}",
        )
        seen.add(sample.id)
    _check(expected and seen == expected, "训练或验证样本缺少发布尺寸")


def _refinement_counts(doc, args):
    """核对几何加权的实际激活量。仅由形状可以导出上界，不能替代逐帧重算。"""
    from pitchside_ads.train.board_refinement import geometry

    report = doc["refinement"]
    expected = {
        "steps",
        "min_area",
        "band_radius",
        "fragment_steps",
        "fragments",
        "region_pixels",
        "background_steps",
        "background_pixels",
        "background_at_half",
    }
    _check(
        set(report) == expected and all(type(n) is int and n >= 0 for n in report.values()),
        "微调计数存在额外字段、缺项或非整数",
    )
    steps = doc["updates"]
    area, band = geometry(args["imgsz"])
    pixels = math.prod(doc["shape"]) * doc["train"] * args["epochs"]
    _check(
        report["steps"] == steps and report["min_area"] == area and report["band_radius"] == band,
        "微调总更新次数或区域尺度不符",
    )
    used, components, region = (report[k] for k in ("fragment_steps", "fragments", "region_pixels"))
    if args["fragment_gain"]:
        _check(
            0 < used <= steps and used <= components and components * area <= region <= pixels,
            "微调片段计数不符",
        )
    else:
        _check(used == components == region == 0, "未启用的片段加权出现记录")
    bg, total, high = (
        report[k] for k in ("background_steps", "background_pixels", "background_at_half")
    )
    if args["background_gain"]:
        _check(bg == steps and 0 < total <= pixels and high <= total, "微调背景计数不符")
    else:
        _check(bg == total == high == 0, "未启用的背景加权出现记录")


def _exposure_counts(doc, args, inputs):
    """按 v1 的随机数消耗顺序独立复算全轮次事件，不需要图像或训练权重。"""
    if "local_exposure" not in args:
        _check(
            "local_exposure" not in doc and "local_exposure_sha256" not in inputs,
            "未启用局部光照却出现增强记录或源码摘要",
        )
        return

    import numpy as np

    report = doc.get("local_exposure")
    digest = inputs.get("local_exposure_sha256")
    expected = {
        "protocol": "board-local-exposure-v1",
        "source_sha256": digest,
        "seed": args["seed"],
        "imgsz": args["imgsz"],
        "samples": doc["train"] * args["epochs"],
        "shadow": 0,
        "glare": 0,
        "skipped": 0,
    }
    _check(
        args["local_exposure"] is True
        and _sha256(digest)
        and type(doc["train"]) is int
        and doc["train"] > 0
        and isinstance(report, dict)
        and set(report) == set(expected)
        and all(type(report[k]) is type(v) for k, v in expected.items()),
        "局部光照开关、源码摘要或计数字段无效",
    )
    for epoch in range(args["epochs"]):
        for index in range(doc["train"]):
            rng = np.random.default_rng([13, args["seed"], index, epoch])
            if rng.random() >= 1 / 3:
                expected["skipped"] += 1
            else:
                rng.random(4)  # 中心两轴、方向、过渡宽度
                expected["shadow" if rng.random() < 0.5 else "glare"] += 1
    _check(report == expected, "局部光照协议、源码摘要、样本覆盖或事件计数不符")


def _refine_evidence(entry, config, args, inputs, counts, client, trusted):
    from types import SimpleNamespace

    from pitchside_ads.train.trainers.board_union_refine import BoardRefinementTrainer

    trainer = BoardRefinementTrainer(**config["trainer"]["params"])
    _check(
        args["parent"] == trainer.parent and args["parent_sha256"] == trainer.parent_sha256,
        "微调父训练引用或摘要不匹配",
    )
    sources = trainer.input_files()
    _check(
        inputs["parent_sha256"] == trainer.parent_sha256 == hash_file(sources["parent"])
        and all(_sha256(inputs[f"{key}_sha256"]) for key in ("refine_objective", "refine_train")),
        "微调父权重或附加训练代码摘要无效",
    )
    version = find_version(*inputs["dataset"].split("@"))
    job = SimpleNamespace(version=version, framework=config["framework"])
    _check(
        trainer._parent_ok(job),
        "微调父训练身份、初始化数据或追踪不一致",
    )
    result = _union_evidence(entry, config, args, inputs, counts, client, trusted, refine=True)
    _refinement_counts(result["union"], args)
    result["sources"].update(
        {key: inputs[f"{key}_sha256"] for key in ("refine_objective", "refine_train")}
    )
    return result


def _context_counts(doc, args, inputs, model=None):
    """核对语义分支是否真实启用。可信回读时逐张量复核冻结特征没有漂移。"""
    from pitchside_ads.models import dino_features as features

    fusion, phase = args["fusion"], args["phase"]
    expected_sha = features.SHA256 if fusion else None
    target = list(features.patch_size(*doc["shape"], 24 if phase else 16)) if fusion else None
    record = doc.get("context")
    frozen = features.PARAMETERS if fusion else 0
    _check(
        isinstance(record, dict)
        and type(record.get("steps")) is int
        and type(record.get("trainable")) is int
        and type(record.get("frozen")) is int
        and record["steps"] == doc["updates"]
        and record["frozen"] == frozen
        and record["trainable"] > 0
        and record["trainable"] + frozen == doc["parameters"]
        and record["semantic_shape"] == target
        and record["semantic_sha256"] == expected_sha
        and ("semantic_sha256" in inputs) == fusion
        and ("semantic_sha256" in args) == fusion
        and inputs.get("semantic_sha256") == args.get("semantic_sha256") == expected_sha,
        "语义训练的更新、投影尺寸、冻结参数或预训练摘要不符",
    )
    if fusion:
        path = pretrained_dir() / features.FILENAME
        _check(
            path.is_file()
            and path.stat().st_size == features.N_BYTES
            and hash_file(path) == expected_sha,
            "本机语义预训练文件与发布版本不符",
        )
    if model is None:
        return
    _check(
        sum(p.numel() for p in model.parameters() if p.requires_grad) == record["trainable"]
        and sum(p.numel() for p in model.parameters() if not p.requires_grad) == frozen,
        "回读网络的可训练参数量不符",
    )
    if fusion:
        import torch

        origin = features.read_pretrained(path)
        actual = model.reader.state_dict()
        _check(
            actual.keys() == origin.keys()
            and all(
                t.dtype == origin[k].dtype and torch.equal(t, origin[k]) for k, t in actual.items()
            ),
            "语义冻结张量与预训练文件不一致",
        )


def _context_evidence(entry, config, args, inputs, counts, client, trusted):
    return _union_evidence(entry, config, args, inputs, counts, client, trusted, context=True)


def _union_evidence(
    entry, config, args, inputs, counts, client, trusted, *, refine=False, context=False
):
    """按逐像素指标核对缩放验证记录、优化步数、最佳轮次和张量归档。"""
    from functools import partial

    from pitchside_ads.models.board_union import ARCH, PHASE_ARCH, load_network
    from pitchside_ads.train.trainers.board_union import TRAIN_METRICS, VAL_METRICS, _issues

    framework = config["framework"]
    card, folder = entry.card, entry.dir
    expected = {
        **framework,
        "task": "segment",
        "model": config["trainer"]["params"]["model"],
        "optimizer": "AdamW",
    }
    arch = ARCH
    issues = _issues
    loader = load_network
    exposure = config["trainer"]["params"].get("local_exposure", False)
    _check(type(exposure) is bool and (refine or not exposure), "局部光照只能由微调训练器启用")
    if context:
        from pitchside_ads.models import board_context, dino_features
        from pitchside_ads.train.trainers.board_union_context import context_issues

        fusion = config["trainer"]["params"]["fusion"]
        expected["fusion"] = fusion
        if fusion:
            expected["semantic_sha256"] = dino_features.SHA256
        arch = board_context.context_arch(framework["phase"], fusion)
        issues = partial(context_issues, fusion=fusion)
        loader = board_context.load_context
    if refine:
        from pitchside_ads.train.trainers.board_union_refine import refinement_issues

        expected.update({k: config["trainer"]["params"][k] for k in ("parent", "parent_sha256")})
        arch = PHASE_ARCH if framework["phase"] else ARCH
        issues = partial(refinement_issues, local_exposure=exposure)
        if exposure:
            expected["local_exposure"] = True
    _check(
        card.arch == arch
        and card.classes == ["board"]
        and card.task == "segment"
        and args == expected
        and not issues(framework)
        and all(type(args[k]) is type(v) for k, v in expected.items())
        and set(card.metrics) == set(VAL_METRICS),
        "并集训练模型卡或框架参数不符",
    )
    source_keys = ("union_data", "union_train", "union_optim", "decoder")
    if context:
        source_keys += ("context_train", "context_model", "context_features")
    sources = {k: inputs[k + "_sha256"] for k in source_keys}
    _check(
        all(_sha256(v) for v in sources.values()),
        "并集训练代码摘要无效",
    )
    columns = {k: k for k in VAL_METRICS + TRAIN_METRICS}
    epochs = _check_epochs(folder, client, card, framework, columns=columns, bounded=VAL_METRICS)
    raw = read_csv(folder / "framework" / "results.csv")
    for row in raw:
        _check(
            math.isclose(float(row["seg_loss"]), float(row["bce_loss"]) + float(row["dice_loss"])),
            "并集损失分量与总损失不符",
        )
    best = max(raw, key=lambda row: float(row["union_iou"]))
    best_metrics = {k: float(best[k]) for k in VAL_METRICS}
    doc = read_json(folder / "framework" / "union.json")
    device = args["device"]
    expected_device = "cpu" if device == "cpu" else f"cuda:{int(device)}"
    _check(
        doc["best"] == {"epoch": int(best["epoch"]), "metrics": best_metrics}
        and best_metrics == card.metrics
        and doc["arch"] == arch
        and ("refinement" in doc) == refine
        and ("context" in doc) == context
        and doc["selection"] == "max(union_iou, -epoch)"
        and doc["validation_threshold"] == 0.5
        and doc["updates"] == math.ceil(counts["train"] / args["batch"]) * epochs
        and doc["train"] == counts["train"]
        and doc["val"] == counts["val"]
        and doc["device"] == expected_device
        and len(doc["shape"]) == 2
        and all(x > 0 and x % 32 == 0 for x in doc["shape"])
        and max(doc["shape"]) == math.ceil(args["imgsz"] / 32) * 32
        and doc["parameters"] > 0
        and doc["torch"]
        and doc["ultralytics"],
        "并集训练最佳轮次、数据形状或实际更新次数不符",
    )
    _exposure_counts(doc, args, inputs)
    if exposure:
        sources["local_exposure"] = inputs["local_exposure_sha256"]
    checkpoint = model = None
    if trusted:
        import torch

        saved = torch.load(entry.weights, weights_only=True, map_location="cpu")
        _check(
            saved["epoch"] == doc["best"]["epoch"]
            and saved["metrics"] == best_metrics
            and saved["args"] == expected
            and (not exposure or saved["args"]["local_exposure"] is True),
            "并集权重的最佳轮次、指标或参数不符",
        )
        model, _ = loader(entry.weights, "cpu", expected_arch=arch)
        _check(
            sum(p.numel() for p in model.parameters()) == doc["parameters"]
            and all(torch.isfinite(t).all() for t in model.state_dict().values()),
            "并集网络的参数量或权重数值异常",
        )
        checkpoint = {**expected, "epoch": saved["epoch"], "ultralytics": doc["ultralytics"]}
    if context:
        _context_counts(doc, args, inputs, model)
    return {
        "epochs": epochs,
        "framework": args,
        "union": doc,
        "sources": sources,
        "checkpoint": checkpoint,
    }


def _probe_evidence(entry, config, args, inputs, counts, client, trusted):
    from pitchside_ads.train.board_probe_audit import verify_probe
    from pitchside_ads.train.trainers.board_probe import METRICS
    from pitchside_ads.train.trainers.board_union import VAL_METRICS

    epochs = _check_epochs(
        entry.dir,
        client,
        entry.card,
        config["framework"],
        columns={k: k for k in METRICS},
        bounded=VAL_METRICS,
    )
    return verify_probe(entry, config, args, inputs, counts, epochs=epochs, trusted=trusted)


AUDITORS = {
    "yolo": _instance_evidence,
    "board_union": _union_evidence,
    "board_refine": _refine_evidence,
    "board_context": _context_evidence,
    "board_probe": _probe_evidence,
}


def _check_training_copy(data_yaml: Path, evidence: dict) -> None:
    """只读发布目录重算复制前摘要，排除框架随后产生的缓存。"""
    _check(
        isinstance(evidence, dict)
        and evidence.get("temporary") is True
        and evidence.get("yaml_sha256") == hash_file(data_yaml)
        and evidence.get("parts")
        == {part: fingerprint_folder(data_yaml.parent / part) for part in ("train", "val")},
        "训练与验证临时副本的分区或摘要不符",
    )


def verify(ref: str, *, trusted_checkpoint: bool = False) -> dict:
    """仅接受完整训练引用。所有核对通过才返回成功结果。"""
    _check(RUN_REF.fullmatch(ref), "请提供完整训练引用")
    dataset, stage, run_id = ref.split("/")
    _check(stage == "train", "引用的不是训练运行")
    folder = run_dir(stage, run_id, dataset)
    info = read_json(folder / RUN_FILE)
    _check(
        (info["ref"], info["dataset"], info["stage"], info["run_id"])
        == (ref, dataset, stage, run_id)
        and info["status"] == "succeeded"
        and info["error"] is None,
        "训练运行的身份或完成状态不符",
    )
    summary, inputs = info["summary"], info["inputs"]
    config = read_yaml(folder / CONFIG_FILE)
    card = read_card(folder)
    trainer = TRAINERS.entry(config["trainer"]["name"])
    audit = AUDITORS.get(trainer.meta.get("evidence"))
    _check(
        dataset != "football-smoke"
        and not card.simulated
        and not trainer.meta.get("simulated")
        and audit is not None
        and card.predictor == trainer.meta.get("predictor")
        and summary["trainer"] == config["trainer"]["name"],
        "拒绝模拟训练或缺少专项核验能力的训练器",
    )
    _check(
        config["tracking"]["mlflow"] is True
        and summary["tracking"] == "finished"
        and info["mlflow_run"]
        and card.mlflow_run == info["mlflow_run"],
        "本地 MLflow 状态或运行编号不符",
    )
    _check(
        card.ref == ref
        and card.arch == summary["arch"]
        and card.metrics == summary["metrics"]
        and card.imgsz == config["framework"]["imgsz"],
        "模型卡与训练记录不符",
    )
    version = find_version(dataset, inputs["dataset"].partition("@")[2])
    problems = verify_version(version, deep=True)
    _check(not problems, "数据深度核对失败：" + "，".join(problems))
    fingerprints = version.info["fingerprints"]
    _check(
        version.info.get("pipeline_version", 0) >= 3
        and inputs["dataset"] == card.dataset == config["dataset"] == f"{dataset}@{version.version}"
        and inputs["dataset_fp"] == card.dataset_fp == fingerprints["dataset"]
        and inputs["data_run"] == version.info["created_by"],
        "数据版本、指纹或发布运行不符",
    )
    if trainer.meta.get("temporary_train_val") or config["trainer"]["params"].get(
        "optimizer_trace"
    ):
        _check_training_copy(
            version.path / version.info["export"]["data_yaml"], summary.get("training_copy")
        )
    settings = version.info["settings"]
    args = read_yaml(folder / "framework" / "args.yaml")
    _check(
        card.task == settings["task"] == args["task"]
        and card.classes == settings["classes"]
        and (card.task, card.classes) in (("segment", ["board"]), ("obb", ["logo"])),
        "训练任务或类别不符",
    )
    split = version.split()
    counts = {part: len(split.ids(part)) for part in PARTS}
    _check(all(counts.values()), "训练、验证、测试必须都有样本")
    samples = version.samples()
    _check(all(s.status != "unlabeled" for s in samples), "发布版本中存在未标注样本")

    required = trainer.meta.get("pretrained_file")
    source = config["trainer"]["params"].get("model", required)
    _check(
        isinstance(source, str)
        and Path(source).name == source
        and (source == required if required is not None else source.endswith(".pt")),
        "预训练权重路径无效",
    )
    sha = hash_file(pretrained_dir() / source)
    _check(sha == inputs["pretrained_sha256"], "预训练权重 SHA-256 不符")
    entry = ModelEntry(card, folder)
    _check(
        summary["weights"] == card.weights["best"]
        and entry.weights.resolve().is_relative_to(folder.resolve()),
        "模型权重路径不符",
    )
    problems = verify_weights(entry)
    _check(
        not problems and entry.weights.stat().st_size, "模型权重核对失败：" + "，".join(problems)
    )
    best_sha = hash_file(entry.weights)
    _check(card.weights.get("sha256", best_sha) == best_sha, "模型权重 SHA-256 不符")
    client = _client()
    remote = _check_tracking(info, config, client)
    artifacts = _check_artifacts(folder, client, remote)
    details = audit(entry, config, args, inputs, counts, client, trusted_checkpoint)
    if "union" in details:
        _check_union_shape(details["union"]["shape"], args["imgsz"], samples, split)
    return {
        "ok": True,
        "ref": ref,
        "task": card.task,
        "classes": card.classes,
        "dataset": card.dataset,
        "dataset_fp": card.dataset_fp,
        "split_fp": fingerprints["split"],
        "images": counts,
        "code": info["code"],
        "pretrained_sha256": sha,
        "weights": card.weights["best"],
        "weights_sha256": best_sha,
        "mlflow_run": card.mlflow_run,
        "mlflow_status": remote.info.status,
        "artifacts": artifacts,
        "trainer": summary["trainer"],
        "validation": card.metrics,
        **details,
    }


@click.command()
@click.argument("ref")
@click.option(
    "--trusted-checkpoint", is_flag=True, help="仅限本机自产可信权重，回读 PT 内的实际训练参数。"
)
def main(ref: str, trusted_checkpoint: bool):
    """只读验收完整训练引用 REF，输出 JSON，核对失败时返回非零退出码。"""
    try:
        with diagnostics_to_stderr():
            result = json.dumps(
                verify(ref, trusted_checkpoint=trusted_checkpoint),
                ensure_ascii=False,
                allow_nan=False,
            )
    except Exception as exc:
        click.echo(json.dumps({"ok": False, "ref": ref, "error": str(exc)}, ensure_ascii=False))
        raise click.exceptions.Exit(1) from exc
    click.echo(result)


if __name__ == "__main__":
    main()

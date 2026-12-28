"""仅在新建单类标志 OBB 模型时，用本次训练副本初始化分类投影。"""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils.ops import xyxyxyxy2xywhr

from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.train.logo_strip import LogoStripTrainer
from pitchside_ads.train.logo_window import LogoWindowTrainer
from pitchside_ads.train.prototype_audit import PRETRAINED as SOURCE_SHA
from pitchside_ads.train.prototype_audit import TRAIN_FP

STRIDES = (8, 16, 32)
METHOD = "tal-mean-contrast-v1"
BATCH = 4


def _support_files(t):
    """只匹配本次运行副本下安装的 PNG 和一一对应的 OBB 标签。"""
    root = Path(t.args.data)
    run = Path(t.save_dir)
    if (
        not run.is_absolute()
        or run.name != "framework"
        or root.name != "data.yaml"
        or root.parent.parent != run.parent
        or not (root.parent.name == "data" or root.parent.name.startswith("trainval-"))
        or run.resolve() != run
        or root.resolve() != root
        or not root.is_file()
    ):
        raise ValueError("原型初始化需要本次运行的训练副本")
    train = root.parent / "train"
    if t.data.get("train") != str(train / "images"):
        raise ValueError("训练副本与训练器目录不一致")

    def collect(kind, suffix):
        folder = train / kind / "train"
        if folder.resolve() != folder or not folder.is_dir():
            raise ValueError("训练副本缺少图片或标签目录")
        files = {}
        for game in sorted(folder.iterdir()):
            if game.resolve() != game or not game.is_dir():
                raise ValueError("比赛目录无效或重定向到别处")
            for file in sorted(game.iterdir()):
                if file.resolve() != file or file.suffix != suffix or not file.is_file():
                    raise ValueError("训练样本路径无效或重定向到别处")
                files[(game.name, file.stem)] = file
        return files

    images = collect("images", ".png")
    labels = collect("labels", ".txt")
    if len(images) != 19 or images.keys() != labels.keys():
        raise ValueError("原型初始化需要图框一一对应")
    return [(images[k], labels[k]) for k in images]


def _batch(pairs, size, records):
    images, coords, indices = [], [], []
    for i, (img, label) in enumerate(pairs):
        content = img.read_bytes()
        text = label.read_bytes()
        records.append(
            [
                img.relative_to(img.parents[3]).as_posix(),
                sha256(content).hexdigest(),
                sha256(text).hexdigest(),
            ]
        )
        im = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("训练图无法解码")
        h, w = im.shape[:2]
        ratio = size / max(h, w)
        new = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        x, y = (size - new[0]) // 2, (size - new[1]) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[y : y + new[1], x : x + new[0]] = cv2.resize(
            im, new, interpolation=cv2.INTER_LINEAR
        )[:, :, ::-1]
        values = np.loadtxt(text.splitlines(), ndmin=2)
        if (
            not len(values)
            or values.shape[1] != 9
            or not np.isfinite(values).all()
            or np.any(values[:, 0] != 0)
            or values.min() < 0
            or values.max() > 1
        ):
            raise ValueError("训练副本含无效标志四角框")
        boxes = xyxyxyxy2xywhr(values[:, 1:].reshape(-1, 4, 2) * new + np.array([x, y]))
        if not np.isfinite(boxes).all() or boxes[:, 2:4].min() < 2:
            raise ValueError("支持集中存在会被 OBB 损失过滤的标志")
        boxes[:, :4] /= size
        images.append(canvas)
        coords.append(boxes)
        indices.extend([i] * len(boxes))
    return dict(
        img=torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255,
        cls=torch.zeros(len(indices), 1),
        batch_idx=torch.tensor(indices),
        bboxes=torch.tensor(np.concatenate(coords), dtype=torch.float32),
    )


def _digest(weight, bias):
    return sha256(
        torch.cat((weight.flatten(), bias.flatten())).detach().numpy().tobytes()
    ).hexdigest()


def _projection(positive, average):
    delta = positive - average
    length = delta.norm()
    if not torch.isfinite(length) or length <= 0:
        raise ValueError("分类特征均值差无效")
    # 支持集正例和全图平均 logit 差为 1，方向较弱时以 1/sqrt(3) 限制行范数。
    w = delta / (length * length.clamp_min(math.sqrt(3)))
    return w, -w @ average


class _Level:
    def __init__(self):
        self.locations = self.positive = self.targets = 0
        self.mass = 0.0
        self.total = torch.zeros(128, dtype=torch.float64)
        self.weighted = torch.zeros_like(self.total)

    def add(self, features, quality, indices):
        if not torch.isfinite(quality).all() or (quality < 0).any() or (quality > 1.00001).any():
            raise ValueError("任务对齐质量含异常值")
        mask = quality > 0
        rows, cols = mask.nonzero(as_tuple=True)
        ids = set(zip(rows.tolist(), indices[rows, cols].tolist(), strict=True))
        self.targets += len(ids)
        self.locations += quality.numel()
        self.positive += int(mask.sum())
        self.mass += float(quality.double().sum())
        self.total += features.sum((0, 2), dtype=torch.float64)
        self.weighted += features.transpose(1, 2)[mask].double().T @ quality[mask].double()
        return ids

    def fit(self, layer, stride):
        if not self.mass > 0 or not self.targets:
            raise ValueError("该尺度缺少有效标志")
        mean = self.total / self.locations
        positive = self.weighted / self.mass
        w, correction = _projection(positive, mean)
        new = w.float().reshape_as(layer.weight)
        bias = layer.bias + correction.float()
        if not torch.isfinite(bias).all() or not torch.isfinite(new).all():
            raise ValueError("分类投影产生非有限值")
        info = dict(
            stride=stride,
            locations=self.locations,
            positive=self.positive,
            covered_boxes=self.targets,
            quality_sum=self.mass,
            parameters=layer.weight.numel() + 1,
            before_sha256=_digest(layer.weight, layer.bias),
            after_sha256=_digest(new, bias),
            before_l2=float(layer.weight.norm()),
            after_l2=float(new.norm()),
            delta_l2=float((new - layer.weight).norm()),
            before_bias=float(layer.bias.item()),
            after_bias=float(bias.item()),
            bias_shift=float((bias - layer.bias).item()),
            contrast_l2=float((positive - mean).norm()),
            support_logit_gap=float(w @ (positive - mean)),
        )
        return new, bias, info


def _observe(probe, criterion, batch, levels):
    """分类分数固定为零，避免随机投影参与 TAL 分配。按图片与框序号去重。"""
    captured = []
    assigned = []
    hooks = [
        b[-1].register_forward_pre_hook(lambda _, args: captured.append(args[0].flatten(2)))
        for b in probe.model[-1].cv3
    ]
    hooks.append(
        criterion.assigner.register_forward_hook(lambda _m, _args, out: assigned.append(out))
    )
    try:
        raw = probe(batch["img"])
        criterion.loss(dict(raw, scores=torch.zeros_like(raw["scores"])), batch)
    finally:
        for hook in hooks:
            hook.remove()
    (alignment,) = assigned
    quality = alignment[2].squeeze(-1)
    if ((quality > 0) & ~alignment[3].bool()).any():
        raise ValueError("背景位置包含非零分配")
    sizes = [x.shape[-1] for x in captured]
    hits = set()
    for level, x, y, idx in zip(
        levels, captured, quality.split(sizes, 1), alignment[4].split(sizes, 1), strict=True
    ):
        hits.update(level.add(x, y, idx))
    counts = batch["batch_idx"].bincount(minlength=len(batch["img"])).tolist()
    if any(i < 0 or i >= len(counts) or j < 0 or j >= counts[i] for i, j in hits):
        raise ValueError("目标分配索引越界")
    return len(hits)


@contextmanager
def _isolated():
    py, npstate, threads = random.getstate(), np.random.get_state(), torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(min(2, threads))
            yield
        finally:
            torch.set_num_threads(threads)
            np.random.set_state(npstate)
            random.setstate(py)


@torch.no_grad()
def _calibrate(model, t, pairs):
    start = perf_counter()
    layers = [b[-1] for b in model.model[-1].cv3]
    if (
        model.stride.tolist() != list(STRIDES)
        or len(layers) != 3
        or any(
            layer.weight.shape != (1, 128, 1, 1)
            or layer.bias is None
            or layer.weight.dtype != torch.float32
            or layer.weight.device.type != "cpu"
            for layer in layers
        )
    ):
        raise ValueError("原型初始化要求三个 CPU 单类标志分类投影")
    probe = deepcopy(model).float().cpu().train()
    probe.args = t.args
    probe.nc = 1
    criterion = probe.init_criterion()
    records = []
    levels = [_Level() for _ in STRIDES]
    covered = boxes = batches = 0
    size = t.args.imgsz
    for offset in range(0, len(pairs), BATCH):
        batch = _batch(pairs[offset : offset + BATCH], size, records)
        batches += 1
        boxes += len(batch["cls"])
        covered += _observe(probe, criterion, batch, levels)
    if fingerprint_of(records) != TRAIN_FP or covered != boxes or boxes != 69:
        raise ValueError("支持集图框摘要不符或标志没有全部获得有效分配")
    plans = [
        level.fit(layer, stride)
        for level, layer, stride in zip(levels, layers, STRIDES, strict=True)
    ]
    # 所有层都有效才写回。模型仍为原生 OBBModel，不附带额外参数或 hook。
    for layer, (new, bias, _) in zip(layers, plans, strict=True):
        layer.weight.copy_(new)
        layer.bias.copy_(bias)
    return dict(
        method=METHOD,
        device="cpu",
        pretrained_sha256=SOURCE_SHA,
        train_fingerprint=fingerprint_of(records),
        train_images=len(records),
        train_boxes=boxes,
        covered_boxes=covered,
        imgsz=size,
        batch=BATCH,
        forward_batches=batches,
        backward_batches=0,
        optimizer_steps=0,
        parameters=sum(p[2]["parameters"] for p in plans),
        seconds=perf_counter() - start,
        levels=[p[2] for p in plans],
    )


class _Prototype:
    def get_model(self, cfg=None, weights=None, verbose=True):
        if (
            hasattr(self, "_prototype")
            or self.args.resume
            or self.args.task != "obb"
            or self.data.get("names") != {0: "logo"}
            or self.data.get("nc") != 1
            or self.data.get("channels") != 3
            or type(self.args.imgsz) is not int
            or self.args.imgsz != 960
            or self.args.batch != BATCH
            or self.args.fraction != 1.0
            or self.world_size > 1
            or self.args.pretrained is not True
            or weights is None
            or len(weights.names) != 15
        ):
            raise ValueError("仅允许单设备单类标志 OBB 首次加载预训练模型")
        path = Path(weights.pt_path)
        if path.name != "yolo11s-obb.pt" or sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
            raise ValueError("预训练权重与预定版本不一致")
        pairs = _support_files(self)
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        with _isolated():
            self._prototype = _calibrate(model, self, pairs)
        return model

    def prototype_evidence(self):
        return deepcopy(self._prototype)


class LogoPrototypeTrainer(_Prototype, OBBTrainer):
    """标准 OBB 训练，只改变初始投影。"""


class LogoStripPrototypeTrainer(_Prototype, LogoStripTrainer):
    """保留长条拼接和单图收尾。"""


class LogoWindowPrototypeTrainer(_Prototype, LogoWindowTrainer):
    """保留附图子窗、长条拼接和单图收尾。"""

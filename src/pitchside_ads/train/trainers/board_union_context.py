"""在相同并集训练循环下比较整图上下文和匹配分辨率的对照组。"""

from __future__ import annotations

from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import pretrained_dir
from pitchside_ads.models import board_context, dino_features
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers.board_union import (
    DEFAULTS,
    BoardUnionTrainer,
    UnionObjective,
    _issues,
)

CONTEXT_DEFAULTS = {**DEFAULTS, "phase": True, "imgsz": 1536, "degrees": 4.0}


def context_issues(framework: dict, *, fusion: bool) -> list[str]:
    errors = _issues({k: v for k, v in framework.items() if k not in ("phase", "degrees")})
    phase = framework.get("phase")
    if type(phase) is not bool or (not phase and not fusion):
        errors.append("输入长边 960 的原头对照请使用 board-union，新增组需要四相位或语义分支")
    degrees = framework.get("degrees")
    if type(degrees) not in (int, float) or not 0 <= degrees <= 180:
        errors.append("旋转范围须为 0 到 180 度内的有限数值")
    if framework.get("edge_gain") != 0:
        errors.append("整图语义实验未启用边缘加权")
    return errors


class ContextObjective(UnionObjective):
    """与并集基线相同的损失，记录可训练参数及冻结分支的实际信息。"""

    def __init__(self, args, network):
        super().__init__(args)
        self.trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
        self.frozen = sum(p.numel() for p in network.parameters() if not p.requires_grad)
        self.steps = 0
        self.shape = None

    def prepare(self, masks, device):
        self.steps += 1
        self.shape = tuple(int(x) for x in masks.shape[-2:])
        return None

    def evidence(self):
        args = self.args
        shape = None
        if args["fusion"] and self.shape:
            shape = list(dino_features.patch_size(*self.shape, 24 if args["phase"] else 16))
        return {
            "context": {
                "steps": self.steps,
                "trainable": self.trainable,
                "frozen": self.frozen,
                "semantic_shape": shape,
                "semantic_sha256": args.get("semantic_sha256"),
            }
        }


@TRAINERS.register(
    "board-context",
    description="固定并集配方，比较整图自监督特征与匹配的局部卷积对照",
    requires=("ultralytics", "torch", "cv2"),
    extra="train",
    predictor="board-context",
    evidence="board_context",
    temporary_train_val=True,
)
class BoardContextTrainer(BoardUnionTrainer):
    def __init__(self, *, model: str = "yolo11s-seg.pt", fusion: bool = False):
        super().__init__(model=model)
        if type(fusion) is not bool:
            raise ConfigError("trainer.params.fusion 须为布尔值")
        self.fusion = fusion

    def defaults(self):
        return CONTEXT_DEFAULTS.copy()

    def input_files(self):
        path = Path(__file__).resolve()
        files = {
            **super().input_files(),
            "context_train": path,
            "context_model": path.parents[2] / "models" / "board_context.py",
            "context_features": path.parents[2] / "models" / "dino_features.py",
        }
        if self.fusion:
            files["semantic"] = pretrained_dir() / dino_features.FILENAME
        return files

    def check_framework(self, framework):
        return context_issues(framework, fusion=self.fusion)

    def preflight(self, job):
        issues = super().preflight(job)
        if self.fusion:
            path = self.input_files()["semantic"]
            if not path.is_file():
                issues.append(f"缺少 models/pretrained/{path.name}")
            elif (
                path.stat().st_size != dino_features.N_BYTES
                or hash_file(path) != dino_features.SHA256
            ):
                issues.append("DINOv2-S/14 语义权重长度或 SHA-256 不符")
        return issues

    def arguments(self, job):
        args = {**super().arguments(job), "fusion": self.fusion}
        if self.fusion:
            args["semantic_sha256"] = dino_features.SHA256
        return args

    def initialize(self, args):
        paths = self.input_files()
        features = dino_features.read_pretrained(paths["semantic"]) if self.fusion else None
        network = board_context.build_context(
            paths["pretrained"], phase=args["phase"], features=features
        )
        arch = board_context.context_arch(args["phase"], self.fusion)
        return network, arch, ContextObjective(args, network)

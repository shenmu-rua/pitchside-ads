"""从同一种子并集父模型重新建立优化器和 EMA，在独立副本上全层微调。"""

from __future__ import annotations

import math
import re
from pathlib import Path

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json, read_yaml
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import run_dir
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.models.board_union import ARCH, PHASE_ARCH, TASK, expand_projection, load_network
from pitchside_ads.models.card import read_card
from pitchside_ads.train.board_refinement import RefinementObjective
from pitchside_ads.train.registry import TRAINERS, TrainJob
from pitchside_ads.train.trainers.board_union import DEFAULTS, BoardUnionTrainer, _issues

REFINE_DEFAULTS = {
    **DEFAULTS,
    "epochs": 32,
    "warmup_epochs": 2,
    "encoder_lr": 0.00004,
    "lr": 0.00025,
    "phase": False,
    "degrees": 4.0,
    "fragment_gain": 0.0,
    "background_gain": 0.0,
}
EXTRA = REFINE_DEFAULTS.keys() - DEFAULTS.keys()
PARENT_BEST = "framework/weights/best.pt"


def refinement_issues(framework: dict, *, local_exposure: bool = False) -> list[str]:
    problems = _issues({k: v for k, v in framework.items() if k not in EXTRA})
    if framework.get("edge_gain") != 0:
        problems.append("二阶段微调不同时使用边界加权")
    if type(framework.get("phase")) is not bool:
        problems.append("framework.phase 须为布尔值")
    for key in ("degrees", "fragment_gain", "background_gain"):
        value = framework.get(key)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key == "degrees" and value > 180)
        ):
            problems.append(f"微调参数 framework.{key} 无效")
    if type(local_exposure) is not bool:
        problems.append("trainer.params.local_exposure 须为布尔值")
    elif local_exposure and any(
        framework.get(k) != v
        for k, v in {
            "imgsz": 1536,
            "phase": False,
            "degrees": 4.0,
            "fragment_gain": 0.0,
            "background_gain": 0.0,
        }.items()
    ):
        problems.append("局部光照对照要求 1536 输入、单值投影、±4° 且不启用额外损失")
    return problems


def source_args(model: str, seed: int) -> dict:
    """只接受基线配方的单值投影父模型，防止混入另一阶段训练或边界加权。"""
    return {**DEFAULTS, "model": model, "seed": seed, "task": TASK, "optimizer": "AdamW"}


@TRAINERS.register(
    "board-refine",
    description="从同种子稠密并集权重微调，可独立设置四相位输出和困难片段损失",
    requires=("ultralytics", "torch", "cv2"),
    extra="train",
    predictor="board-union",
    evidence="board_refine",
    temporary_train_val=True,
)
class BoardRefinementTrainer(BoardUnionTrainer):
    def __init__(
        self,
        *,
        model: str = "yolo11s-seg.pt",
        parent: str = "",
        parent_sha256: str = "",
        local_exposure: bool = False,
    ):
        super().__init__(model=model)
        if type(local_exposure) is not bool:
            raise ConfigError("trainer.params.local_exposure 须为布尔值")
        self.local_exposure = local_exposure
        if (
            not isinstance(parent, str)
            or not RUN_REF.fullmatch(parent)
            or not parent.startswith("football-board-sn/train/")
        ):
            raise ConfigError("微调要求 trainer.params.parent 为完整的栏面父训练引用")
        if not isinstance(parent_sha256, str) or not re.fullmatch("[0-9a-f]{64}", parent_sha256):
            raise ConfigError("必须提供 trainer.params.parent_sha256 对应的父权重 SHA-256")
        self.parent = parent
        self.parent_sha256 = parent_sha256

    def defaults(self):
        return REFINE_DEFAULTS.copy()

    def check_framework(self, framework):
        return refinement_issues(framework, local_exposure=self.local_exposure)

    def input_files(self):
        here = Path(__file__).resolve()
        dataset, stage, run_id = self.parent.split("/")
        files = {
            **super().input_files(),
            "parent": run_dir(stage, run_id, dataset) / PARENT_BEST,
            "refine_train": here,
            "refine_objective": here.parents[1] / "board_refinement.py",
        }
        if self.local_exposure:
            files["local_exposure"] = here.parents[1] / "board_exposure.py"
        return files

    def _parent_ok(self, job):
        files = self.input_files()
        path = files["parent"]
        folder = path.parents[2]
        if not path.is_file() or not path.resolve().is_relative_to(folder.resolve()):
            return False
        info = read_json(folder / RUN_FILE)
        config = read_yaml(folder / CONFIG_FILE)
        card = read_card(folder)
        version = job.version
        dataset = f"{version.dataset}@{version.version}"
        return (
            self.parent == card.ref == info["ref"]
            and info["status"] == "succeeded"
            and info["error"] is None
            and info["summary"]["trainer"] == config["trainer"]["name"] == "board-union"
            and info["summary"]["tracking"] == "finished"
            and info["code"]["dirty"] is False
            and bool(card.mlflow_run)
            and card.mlflow_run == info["mlflow_run"]
            and card.dataset == info["inputs"]["dataset"] == config["dataset"] == dataset
            and card.dataset_fp
            == info["inputs"]["dataset_fp"]
            == version.info["fingerprints"]["dataset"]
            and card.arch == ARCH
            and not card.simulated
            and card.task == TASK
            and card.classes == ["board"]
            and card.imgsz == DEFAULTS["imgsz"]
            and card.predictor == "board-union"
            and config["framework"] == {**DEFAULTS, "seed": job.framework["seed"]}
            and config["trainer"]["params"]["model"] == self.model
            and info["inputs"]["pretrained_sha256"] == hash_file(files["pretrained"])
            and card.weights["best"] == info["summary"]["weights"] == PARENT_BEST
            and hash_file(path) == self.parent_sha256
        )

    def preflight(self, job: TrainJob) -> list[str]:
        issues = super().preflight(job)
        if not issues:
            try:
                if not self._parent_ok(job):
                    issues.append("父训练的数据版本、种子、基线配方、追踪状态或权重摘要不符")
            except (KeyError, TypeError, ValueError, OSError, PitchsideError) as exc:
                issues.append(f"无法核对父训练记录：{exc}")
        return issues

    def arguments(self, job):
        args = {
            **super().arguments(job),
            "parent": self.parent,
            "parent_sha256": self.parent_sha256,
        }
        if self.local_exposure:
            args["local_exposure"] = True
        return args

    def initialize(self, args):
        path = self.input_files()["parent"]
        if hash_file(path) != self.parent_sha256:
            raise ConfigError("父权重在预检后有变化")
        model, previous = load_network(path, "cpu", expected_arch=ARCH)
        if (
            previous != source_args(self.model, args["seed"])
            or hash_file(path) != self.parent_sha256
        ):
            raise ConfigError("父权重中的任务、种子、参数或摘要不符")
        if args["phase"]:
            expand_projection(model)
        arch = PHASE_ARCH if args["phase"] else ARCH
        return model.train().requires_grad_(True), arch, RefinementObjective(args)

"""ultralytics 训练器：用 Ultralytics 训练 YOLO 检测模型（ADR 0021）。

Ultralytics 会连带装上几个 GB 的 PyTorch，所以它属于可选依赖组 train（uv sync --extra train），并且只在方法内部
导入：没装它的电脑上，只有这个训练器不可用，测试和 demo 训练器照常。

平台交给它的只有三样：data.yaml、输出目录、framework 段的参数。framework 段的参数名、类型由 Ultralytics 自己检查，
平台不抄一份参数清单（AGENTS.md 第 24 条）。
"""

from __future__ import annotations

import difflib
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.paths import get_workspace, pretrained_dir
from pitchside_ads.train.board_boundary import BoundaryHook, BoundarySpec
from pitchside_ads.train.optimizer_trace import OptimizerTrace, verify_trace
from pitchside_ads.train.registry import TRAINERS, TrainJob, TrainResult

PLATFORM_KEYS = (
    "model",
    "data",
    "project",
    "name",
    "exist_ok",
    "mode",
    "task",
)  # 由平台设置，配方里不要写
METRIC_KEYS = {  # 平台的列名 → Ultralytics 的指标名
    "mask_mAP50": "metrics/mAP50(M)",
    "mask_mAP50-95": "metrics/mAP50-95(M)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50-95": "metrics/mAP50-95(B)",
}


def valid_logo_validation(framework: dict[str, Any]) -> bool:
    """固定对照使用全量训练样本，逐轮在独立验证集上选模。"""
    fraction = framework.get("fraction")
    return (
        framework.get("split") == "val"
        and framework.get("val") is True
        and type(fraction) in (int, float)
        and fraction == 1.0
    )


@TRAINERS.register(
    "ultralytics",
    description="用 Ultralytics 训练 YOLO 检测模型",
    requires=("ultralytics",),
    extra="train",
    predictor="ultralytics",  # 训练出的模型用哪个预测器运行（D6）
    evidence="yolo",
)
class UltralyticsTrainer:
    """Ultralytics 训练器。

    Args:
        model: 预训练权重的文件名，放在 models/pretrained/ 下。
        edge_gain: 可见栏面内外边缘的额外权重。两项系数均为零时保持原生训练。
        gap_gain: 水平缺口附近边缘的额外权重。
        radius_px: 边缘带半径，单位为网络输入像素。
        span_px: 水平缺口向左右各自搜索的距离，单位为网络输入像素。
        logo_strip: 为单类栏内标志 OBB 训练启用四角约束长条拼接。
        logo_window: 只对长条拼接的附图随机取完整标志子窗。
        logo_prototype: 在训练副本上初始化单类标志分类投影，保留原生推理结构。
        optimizer_trace: 记录固定批次 logo OBB 训练的 AdamW 更新和实际学习率。
    """

    def __init__(
        self,
        *,
        model: str = "yolo11n.pt",
        edge_gain: float = 0.0,
        gap_gain: float = 0.0,
        radius_px: int = 4,
        span_px: int = 32,
        logo_strip: bool = False,
        logo_window: bool = False,
        logo_prototype: bool = False,
        optimizer_trace: bool = False,
    ) -> None:
        if Path(model).name != model or "/" in model or "\\" in model or not model.endswith(".pt"):
            raise ConfigError("预训练权重须为 models/pretrained 下的 .pt 文件名")
        self.model = model
        self.logo_strip = logo_strip
        self.logo_window = logo_window
        self.logo_prototype = logo_prototype
        self.optimizer_trace = optimizer_trace
        # 固定标志对照只需在训练期间读写训练、验证副本，框架缓存随该副本释放。
        self.temporary_train_val = optimizer_trace
        self.boundary = BoundarySpec(edge_gain, gap_gain, radius_px, span_px)

    def input_files(self) -> dict[str, Path]:
        files = {"pretrained": pretrained_dir() / self.model}
        if self.boundary.enabled:
            files["board_boundary"] = Path(__file__).resolve().parents[1] / "board_boundary.py"
        if self.logo_strip:
            files["logo_strip"] = Path(__file__).resolve().parents[1] / "logo_strip.py"
        if self.logo_window:
            files["logo_window"] = Path(__file__).resolve().parents[1] / "logo_window.py"
        if self.logo_prototype:
            files["logo_prototype"] = Path(__file__).resolve().parents[1] / "logo_prototype.py"
        if self.optimizer_trace:
            files["optimizer_trace"] = Path(__file__).resolve().parents[1] / "optimizer_trace.py"
        return files

    def defaults(self) -> dict[str, Any]:
        """Ultralytics 的全部默认参数（去掉由平台设置的那几项）。"""
        from ultralytics.cfg import DEFAULT_CFG_DICT

        return {k: v for k, v in DEFAULT_CFG_DICT.items() if k not in PLATFORM_KEYS}

    def preflight(self, job: TrainJob) -> list[str]:
        """权重在不在、参数名对不对、参数值合不合法（让 Ultralytics 自己检查），一次全部列出。"""
        from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg

        problems = []
        weights = pretrained_dir() / self.model
        if not weights.is_file():
            have = (
                sorted(p.name for p in pretrained_dir().glob("*.pt"))
                if pretrained_dir().is_dir()
                else []
            )
            where = weights.relative_to(get_workspace()).as_posix()
            hint = f"已有的权重：{'、'.join(have)}" if have else "先下载预训练权重放到这里"
            problems.append(
                f"{where} 不存在。提示：{hint}，或者把 trainer.params.model 改成已有的权重"
            )
        unknown = []
        for key in job.framework:
            if key in PLATFORM_KEYS:
                problems.append(f"framework.{key} 由平台设置，配方里不要写")
            elif key not in DEFAULT_CFG_DICT:
                unknown.append(key)
                close = difflib.get_close_matches(key, list(DEFAULT_CFG_DICT), n=1, cutoff=0.6)
                guess = f"是不是想写 {close[0]}？" if close else "查看 Ultralytics 的参数说明"
                problems.append(f"framework.{key} 不是 Ultralytics 的参数。提示：{guess}")
        if not unknown:  # 参数名都对，再让 Ultralytics 检查值的类型与范围
            try:
                get_cfg(
                    overrides={k: v for k, v in job.framework.items() if k not in PLATFORM_KEYS}
                )
            except (TypeError, ValueError, SyntaxError) as exc:
                problems.append(f"framework 段的参数值不合法：{exc}")
        if not job.data_yaml.is_file():
            problems.append(f"找不到 {job.data_yaml}")
        problems.extend(self.boundary.preflight(job))
        if self.logo_strip:
            if job.task != "obb" or job.classes != ("logo",):
                problems.append("长条拼接仅适用于单类 logo 四角框训练")
            for key in ("rect", "workers", "shear", "perspective", "mixup", "cutmix", "copy_paste"):
                if job.framework.get(key):
                    problems.append(f"长条拼接需关闭 framework.{key}，使用主进程记录几何变换")
            if not job.framework.get("mosaic"):
                problems.append("长条拼接需要正数 framework.mosaic")
        if self.logo_window:
            f = job.framework
            if (
                not self.logo_strip
                or f.get("mosaic") != 1.0
                or type(f.get("close_mosaic")) is not int
                or type(f.get("epochs")) is not int
                or not 0 < f["close_mosaic"] < f["epochs"]
                or any(f.get(k) for k in ("compile", "resume", "time"))
            ):
                problems.append("附图子窗需要启用 logo_strip、全量拼接和固定轮次的单图收尾")
        if self.logo_prototype:
            from pitchside_ads.train.prototype_audit import VERSION

            f = job.framework
            if (
                job.task != "obb"
                or job.classes != ("logo",)
                or f"{job.version.dataset}@{job.version.version}" != VERSION
                or not self.optimizer_trace
                or self.model != "yolo11s-obb.pt"
                or f.get("pretrained") is not True
                or f.get("fraction", DEFAULT_CFG_DICT["fraction"]) != 1.0
                or f.get("batch") != 4
                or f.get("imgsz") != 960
                or f.get("workers") != 0
                or f.get("nbs") != 8
                or f.get("optimizer") != "AdamW"
                or f.get("resume")
            ):
                problems.append(
                    "原型初始化需要固定版本的完整单类标志、960 输入、4 图批次和 nbs=8 的 AdamW 对照"
                )
        if self.optimizer_trace:
            f = job.framework
            if job.task != "obb" or job.classes != ("logo",):
                problems.append("优化器记录只适用于单类 logo 四角框训练")
            if not valid_logo_validation({**DEFAULT_CFG_DICT, **f}):
                problems.append("标志对照需要 split=val、val=True 和 fraction=1.0")
            if (
                f.get("optimizer") not in ("AdamW", "auto")
                or (f.get("optimizer") == "AdamW" and f.get("warmup_bias_lr") != 0.0)
                or f.get("amp") not in (False, "bf16")
                or f.get("mosaic") != 1.0
                or any(
                    f.get(k)
                    for k in (
                        "compile",
                        "resume",
                        "time",
                        "cos_lr",
                        "rect",
                        "mixup",
                        "cutmix",
                        "copy_paste",
                    )
                )
            ):
                problems.append("优化器记录需要线性 AdamW、零偏置预热、无动态缩放的固定轮次训练")
        return problems

    def train(
        self, job: TrainJob, out: Path, on_epoch: Callable[[dict[str, Any]], None]
    ) -> TrainResult:
        """调用 Ultralytics 训练，产物写在 out 里；每一轮结束把指标换成平台的列名交给 on_epoch。"""
        from ultralytics import YOLO

        model = YOLO(str(pretrained_dir() / self.model))
        actual = getattr(model, "task", "detect")
        if actual != job.task:
            raise ConfigError(f"权重任务 {actual} 与数据集任务 {job.task} 不一致，请检查训练配方")
        reported: set[int] = set()

        def on_fit_epoch_end(trainer: Any) -> None:
            epoch = trainer.epoch + 1
            if (
                epoch in reported or epoch > trainer.epochs
            ):  # 训练结束后的最终验证也会触发一次，不重复记
                return
            # 首轮显存不足时框架可能自动减小 batch，启动时的 args.yaml 不会随之更新。
            requested = job.framework.get("batch")
            if type(requested) is int and requested > 0 and trainer.args.batch != requested:
                raise ConfigError(
                    f"框架实际 batch={trainer.args.batch} 与固定配方 batch={requested} 不符，"
                    "请检查显存并用明确的新配方重跑"
                )
            reported.add(epoch)
            losses = trainer.label_loss_items(trainer.tloss, prefix="train")
            row = {"epoch": epoch, **{k.split("/")[1]: float(v) for k, v in losses.items()}}
            row.update(
                {
                    mine: float(trainer.metrics[theirs])
                    for mine, theirs in METRIC_KEYS.items()
                    if theirs in trainer.metrics
                }
            )
            row["lr"] = float(next(iter(trainer.lr.values()))) if trainer.lr else None
            row["seconds"] = getattr(trainer, "epoch_time", None)
            on_epoch(row)

        hook = BoundaryHook(self.boundary) if self.boundary.enabled else None
        if hook is not None:
            model.add_callback("on_train_start", hook)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        args = {
            **job.framework,
            "data": str(job.data_yaml),
            "project": str(out.parent),
            "name": out.name,
            "exist_ok": True,
        }
        if self.logo_prototype:
            from pitchside_ads.train.logo_prototype import (
                LogoPrototypeTrainer,
                LogoStripPrototypeTrainer,
                LogoWindowPrototypeTrainer,
            )

            args["trainer"] = (
                LogoWindowPrototypeTrainer
                if self.logo_window
                else LogoStripPrototypeTrainer
                if self.logo_strip
                else LogoPrototypeTrainer
            )
        elif self.logo_window:
            from pitchside_ads.train.logo_window import LogoWindowTrainer

            args["trainer"] = LogoWindowTrainer
        elif self.logo_strip:
            from pitchside_ads.train.logo_strip import LogoStripTrainer

            args["trainer"] = LogoStripTrainer
        trace = OptimizerTrace() if self.optimizer_trace else None
        if trace is not None:
            trace.attach(model)
        try:
            with _mlflow_settings(job.tracking_uri):
                results = model.train(**args)
        finally:
            if trace is not None:
                trace.close()
        if trace is not None:
            data = trace.evidence(model.trainer)
            write_json(out / "optimizer_trace.json", data)
            verify_trace(data, job.framework, train_images=data["train_images"])
        if hook is not None:
            write_json(out / "boundary.json", hook.evidence(model.trainer))
        if self.logo_strip:
            write_json(out / "logo_strip.json", model.trainer.strip_evidence())
        if self.logo_window:
            write_json(out / "logo_window.json", model.trainer.window_evidence())
        if self.logo_prototype:
            write_json(out / "logo_prototype.json", model.trainer.prototype_evidence())
        final = getattr(results, "results_dict", {}) or {}
        return TrainResult(
            weights=Path(model.trainer.best),
            metrics={
                mine: float(final[theirs])
                for mine, theirs in METRIC_KEYS.items()
                if theirs in final
            },
            arch=Path(self.model).stem,
            task=actual,
            imgsz=int(job.framework.get("imgsz", 640)),
        )


class _mlflow_settings:
    """训练期间让 Ultralytics 自己的 MLflow 记录与平台一致。

    记录时：把地址告诉它（否则它会写到当前目录下的 mlflow.db），平台已经开启了一条记录，它就记进同一条；
    不记录时：关掉它的 MLflow 集成。只改这一个进程里的设置，不写 Ultralytics 的全局设置文件，结束后恢复原样。
    """

    def __init__(self, uri: str | None) -> None:
        self.uri = uri

    def __enter__(self) -> None:
        from ultralytics.utils import SETTINGS

        self.settings, self.before = (
            SETTINGS,
            (SETTINGS.get("mlflow"), os.environ.get("MLFLOW_TRACKING_URI")),
        )
        dict.__setitem__(SETTINGS, "mlflow", self.uri is not None)  # 绕过它会写文件的 __setitem__
        if self.uri:
            os.environ["MLFLOW_TRACKING_URI"] = self.uri

    def __exit__(self, *exc: object) -> None:
        setting, uri = self.before
        dict.__setitem__(self.settings, "mlflow", setting)
        if uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = uri

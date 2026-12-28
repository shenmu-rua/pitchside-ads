"""评估流程（ADR 0024、0025）：评估也是一次运行。

    核对（gate）→ 准备预测器 → 逐批预测，每张图一行写进 predictions.jsonl（边算边写）→ 计算指标写 metrics.json

运行的输入写明模型和数据集版本，再记下可比较指纹：数据集版本、被评估的那一份有哪些样本、评估参数，
三样都相同的两次评估才能放在一起比。评估参数（置信度默认 0.001）和推理时用的阈值是两回事：
算 mAP 要画出完整的精确率-召回率曲线，需要所有低置信度的预测。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pitchside_ads.common.fileio import append_jsonl, write_json
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.common.run import Run
from pitchside_ads.eval.football_holdout import check_generic_split
from pitchside_ads.eval.gate import EvalTarget
from pitchside_ads.eval.metrics import confusion_matrix, evaluate
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS, load_predictor

PREDICTIONS = "predictions.jsonl"
METRICS = "metrics.json"


@dataclass(frozen=True)
class EvalParams:
    """评估参数。

    Attributes:
        conf: 置信度阈值：评估时要很低，才能画出完整的精确率-召回率曲线。
        iou: 非极大值抑制（NMS）的 IoU 阈值。
        imgsz: 输入尺寸；0 表示用模型训练时的尺寸。
        max_det: 每张图最多几个框。
        batch: 每批几张图（不影响结果，不计入可比较指纹）。
    """

    conf: float = 0.001
    iou: float = 0.7
    imgsz: int = 0
    max_det: int = 300
    batch: int = 16

    def resolved(self, target: EvalTarget) -> dict[str, Any]:
        """影响结果的参数（输入尺寸换成实际值），写进记录、算进可比较指纹。"""
        values = asdict(self)
        values.pop("batch")
        values["imgsz"] = self.imgsz or target.model.card.imgsz
        return values


def comparable_fingerprint(
    target: EvalTarget, params: EvalParams, *, simulated: bool | None = None
) -> str:
    """可比较指纹：数据集版本、被评估的样本、评估参数。三样都相同的评估才能放在一起比。"""
    return fingerprint_of(
        {
            "dataset": f"{target.version.dataset}@{target.version.version}",
            "part": target.part,
            "geometry": "horizontal_box",
            "simulated": target.model.card.simulated if simulated is None else simulated,
            "split_fp": target.version.info["fingerprints"]["split"],
            "samples": fingerprint_of(sorted(s.id for s in target.samples)),
            "params": params.resolved(target),
        }
    )


def run_eval(
    target: EvalTarget, params: EvalParams, *, run: Run, predictor: str | None = None
) -> dict[str, Any]:
    """在一次运行里评估，返回 metrics.json 的内容。

    Raises:
        PredictorUnavailableError、NotRegisteredError、ConfigError: 预测器不可用或参数不对。
        预测器抛出的任何错误：已经算完的预测保留在 predictions.jsonl 里。
    """
    model, version = target.model, target.version
    check_generic_split(f"{version.dataset}@{version.version}", target.part)
    name = predictor or model.card.predictor
    simulated = model.card.simulated or (
        name in PREDICTORS and bool(PREDICTORS.entry(name).meta.get("simulated"))
    )
    comparable = comparable_fingerprint(target, params, simulated=simulated)
    run.add_input("model", model.card.ref)
    run.add_input("dataset", f"{version.dataset}@{version.version}")
    run.add_input("comparable", comparable)

    accepted = {p.name for p in PREDICTORS.params(name)} if name in PREDICTORS else set()
    values = {**params.resolved(target), "batch": params.batch}
    runner = load_predictor(model, name, **{k: v for k, v in values.items() if k in accepted})

    out = run.path(PREDICTIONS)
    predictions: dict[str, list[Detection]] = {}
    for start in range(0, len(target.samples), params.batch):
        chunk = target.samples[start : start + params.batch]
        for sample, found in zip(
            chunk, runner.predict([target.images / s.id for s in chunk]), strict=True
        ):
            append_jsonl(
                out, {"image": sample.id, "detections": [d.to_dict() for d in found]}
            )  # 边算边写
            predictions[sample.id] = found

    classes = list(model.card.classes)
    metrics = evaluate(target.samples, predictions, classes)
    metrics.update(
        model=model.card.ref,
        dataset=f"{version.dataset}@{version.version}",
        part=target.part,
        predictor=name,
        geometry="horizontal_box",
        simulated=simulated,
        task=model.card.task,
        params=params.resolved(target),
        comparable=comparable,
        overlap={"images": target.overlap, "of": len(target.samples)}
        if target.other_data
        else None,
        confusion=confusion_matrix(target.samples, predictions, classes),
    )
    write_json(run.path(METRICS), metrics)
    run.summary.update({k: metrics[k] for k in ("images", "mAP50", "mAP50-95")})
    return metrics

"""独立工程验收。用本地合成图跑课程 demo，验证 MLflow 双向追踪。"""

import json
import logging
import subprocess
import sys
from pathlib import Path

from pitchside_ads.common.paths import get_workspace
from pitchside_ads.train.tracking import tracking_uri


def main():
    from mlflow import MlflowClient

    root = get_workspace()

    def pitchside(*args):
        subprocess.run([sys.executable, "-m", "pitchside_ads", *args], cwd=root, check=True)

    def new_run(stage, *args):
        folder = root / "runs/football-smoke" / stage
        before = set(folder.glob("*/run.json"))
        pitchside(*args)
        [record] = set(folder.glob("*/run.json")) - before
        return record, json.loads(record.read_text(encoding="utf8"))

    pitchside("init")
    pitchside("registry", "doctor")
    for config in sorted((root / "configs/datasets").glob("*.yaml")):
        pitchside("registry", "check", config.stem)
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sample.py").resolve())], check=True
    )
    pitchside("data", "check", "football-smoke")
    pitchside("data", "prepare", "football-smoke")
    pitchside("data", "verify", "football-smoke", "--deep")
    report, summary = new_run("report", "data", "report", "football-smoke")
    if not summary["summary"]["quality_detail"] or not all(
        (report.parent / file).stat().st_size
        for file in ("quality.md", "quality.json", "distribution.md", "distribution.json")
    ):
        raise RuntimeError("数据分布或质检明细缺失")
    pitchside("train", "check", "football-demo")
    record, info = new_run("train", "train", "run", "football-demo")
    client = MlflowClient(tracking_uri=tracking_uri())
    run = client.get_run(info["mlflow_run"])
    artifacts = {a.path for a in client.list_artifacts(info["mlflow_run"])}
    steps = {v.step for v in client.get_metric_history(info["mlflow_run"], "precision")}
    card = json.loads((record.parent / "model.json").read_text(encoding="utf8"))
    if (
        run.info.status != "FINISHED"
        or run.data.tags["pitchside.ref"] != info["ref"]
        or info["summary"].get("tracking") != "finished"
        or card["mlflow_run"] != info["mlflow_run"]
        or not card["simulated"]
        or card["task"] != "segment"
        or run.data.tags.get("pitchside.dataset_fp") != info["inputs"]["dataset_fp"]
        or not {"metrics.csv", "config.yaml", "model.json"} <= artifacts
        or steps != set(range(1, int(run.data.params["framework.epochs"]) + 1))
        or not run.data.params
        or not run.data.metrics
    ):
        raise RuntimeError("MLflow 与本地记录不一致或缺少参数/指标")
    logging.info("MLflow 验证通过 %s", run.info.run_id)
    pitchside("model", "alias", info["ref"], "football-demo")
    _, evaluation = new_run("eval", "eval", "run", info["ref"], "--part", "val")
    pitchside("eval", "errors", evaluation["ref"], "--apply-thresholds")
    updated = json.loads((record.parent / "model.json").read_text(encoding="utf8"))
    if updated["thresholds_from"] != evaluation["ref"] or "board" not in updated["thresholds"]:
        raise RuntimeError("验证集阈值没有归档")
    _, inferred = new_run("infer", "infer", "run", "football-demo")
    output = root / "runs" / inferred["ref"] / "detections.jsonl"
    if len(output.read_text(encoding="utf8").splitlines()) != 4:
        raise RuntimeError("离线流水线帧数不符")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

"""独立工程验收。用本地合成图跑课程 demo，验证 MLflow 双向追踪。"""

import json
import logging
import subprocess
import sys
from pathlib import Path

from odplatform.common.paths import get_workspace
from odplatform.train.tracking import tracking_uri


def main():
    from mlflow import MlflowClient

    root = get_workspace()

    def odp(*args):
        subprocess.run([sys.executable, "-m", "odplatform", *args], cwd=root, check=True)

    odp("init")
    odp("registry", "list")
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sample.py").resolve())], check=True
    )
    odp("data", "prepare", "football-smoke")
    odp("train", "check", "football-demo")
    folder = root / "runs/football-smoke/train"
    before = set(folder.glob("*/run.json"))
    odp("train", "run", "football-demo")
    [record] = set(folder.glob("*/run.json")) - before
    info = json.loads(record.read_text(encoding="utf8"))
    run = MlflowClient(tracking_uri=tracking_uri()).get_run(info["mlflow_run"])
    if (
        run.info.status != "FINISHED"
        or run.data.tags["odp.ref"] != info["ref"]
        or not run.data.params
        or not run.data.metrics
    ):
        raise RuntimeError("MLflow 与本地记录不一致或缺少参数/指标")
    logging.warning("MLflow 验证通过 %s", run.info.run_id)
    odp("model", "alias", info["ref"], "football-demo")
    odp("eval", "run", "football-demo", "--part", "val")
    odp("infer", "run", "football-demo")


if __name__ == "__main__":
    main()

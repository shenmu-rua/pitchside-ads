"""本地 MLflow：两边互相记下对方的编号；MLflow 没装、出错都只告警，训练照常完成。"""

import importlib.util
import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.run import start_run
from pitchside_ads.models.card import read_card
from pitchside_ads.train.recipe import parse_recipe
from pitchside_ads.train.service import plan_training, run_training


def train(dataset_version, mlflow=True):
    data = {
        "dataset": "helmet",
        "trainer": "demo",
        "framework": {"epochs": 2},
        "tracking": {"mlflow": mlflow},
    }
    plan = plan_training(
        parse_recipe(data, name="helmet-demo", where="configs/train/helmet-demo.yaml")
    )
    with start_run("train", dataset="helmet", config=plan.config) as run:
        run_training(plan, run=run)
    return run


def test_mlflow_and_the_run_record_point_to_each_other(dataset_version, fake_mlflow, workspace):
    """run.json 和模型说明记下 MLflow 编号；MLflow 里打上平台运行的引用；数据存在工作区的 mlflow/ 下。"""
    run = train(dataset_version)
    assert (
        read_json(run.dir / "run.json")["mlflow_run"] == "4c2e9a1f"
        and read_card(run.dir).mlflow_run == "4c2e9a1f"
    )
    [start] = [c for c in fake_mlflow.calls if c[0] == "start_run"]
    assert start[2]["tags"]["pitchside.ref"] == run.ref
    [uri] = [c[1][0] for c in fake_mlflow.calls if c[0] == "set_tracking_uri"]
    assert uri == f"sqlite:///{(workspace / 'mlflow' / 'mlflow.db').as_posix()}"
    [create] = [c for c in fake_mlflow.calls if c[0] == "create_experiment"]
    assert (
        create[2]["artifact_location"] == (workspace / "mlflow" / "artifacts").as_uri()
    )  # 不放到当前目录下
    assert fake_mlflow.names().count("log_metrics") == 2 and fake_mlflow.names()[-1] == "end_run"


def test_mlflow_failure_does_not_stop_training(dataset_version, fake_mlflow, caplog):
    """MLflow 记录时出错：只告警一次，之后不再记录，训练照常完成、模型照常归档（SRS FR-TRAIN-08 的验收要点）。"""
    fake_mlflow.broken["at"] = "log_metrics"
    run = train(dataset_version)
    assert (
        read_json(run.dir / "run.json")["status"] == "succeeded"
        and (run.dir / "model.json").is_file()
    )
    assert fake_mlflow.names().count("log_metrics") == 1
    assert caplog.text.count("MLflow 记录出错") == 1


def test_mlflow_can_be_turned_off(dataset_version, fake_mlflow):
    """配方里 tracking.mlflow 为 false：一次都不调用 MLflow。"""
    train(dataset_version, mlflow=False)
    assert fake_mlflow.calls == []


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is not None, reason="这台电脑装了 mlflow")
def test_training_without_mlflow_installed_only_warns(dataset_version, caplog):
    """没装 mlflow：告警并提示安装方式，训练照常完成。"""
    run = train(dataset_version)
    assert read_json(run.dir / "run.json")["mlflow_run"] is None
    assert "uv sync --extra train" in caplog.text


def test_ultralytics_logs_into_the_same_mlflow_run(
    dataset_version, fake_ultralytics, fake_mlflow, workspace
):
    """Ultralytics 训练期间：它的 MLflow 集成打开，地址指向工作区；训练结束后恢复原样，不写它的设置文件。"""
    (workspace / "models" / "pretrained" / "yolo11n.pt").write_bytes(b"pretrained")
    data = {
        "dataset": "helmet",
        "trainer": "ultralytics",
        "framework": {"epochs": 1},
        "tracking": {"mlflow": True},
    }
    plan = plan_training(
        parse_recipe(data, name="helmet-yolo", where="configs/train/helmet-yolo.yaml")
    )
    seen = {}
    yolo = sys.modules["ultralytics"].YOLO
    original = yolo.train

    def spy(self, **args):  # 训练进行时看一眼 Ultralytics 的设置和环境变量
        seen["mlflow"], seen["uri"] = (
            fake_ultralytics["settings"]["mlflow"],
            os.environ.get("MLFLOW_TRACKING_URI"),
        )
        return original(self, **args)

    yolo.train = spy
    with start_run("train", dataset="helmet", config=plan.config) as run:
        run_training(plan, run=run)
    assert seen == {
        "mlflow": True,
        "uri": f"sqlite:///{(workspace / 'mlflow' / 'mlflow.db').as_posix()}",
    }
    assert (
        fake_ultralytics["settings"]["mlflow"] is True and "MLFLOW_TRACKING_URI" not in os.environ
    )


# ---------------------------------------------------------------- pitchside train ui
def test_train_ui_points_mlflow_at_the_workspace(workspace, fake_mlflow, monkeypatch):
    """pitchside train ui：用当前的 Python 运行 mlflow ui，数据和文件都指向工作区的 mlflow/。"""
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, check: commands.append(command))
    result = CliRunner().invoke(cli, ["train", "ui", "--port", "5050"])
    assert result.exit_code == 0 and "http://127.0.0.1:5050" in result.stdout
    [command] = commands
    assert command[1:4] == ["-m", "mlflow", "ui"]
    assert command[command.index("--backend-store-uri") + 1].endswith("/mlflow/mlflow.db")
    assert (
        command[command.index("--default-artifact-root") + 1]
        == (workspace / "mlflow" / "artifacts").as_uri()
    )


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is not None, reason="这台电脑装了 mlflow")
def test_train_ui_without_mlflow_explains_how_to_install(workspace):
    """没装 mlflow：报错并提示安装方式。"""
    result = CliRunner().invoke(cli, ["train", "ui"])
    assert result.exit_code == 1 and "uv sync --extra train" in result.stderr


@pytest.mark.parametrize("phase", [None, "create_experiment", "log_metrics", "log_artifact"])
@pytest.mark.parametrize("initial", [None, "file:///isolated-caller"])
def test_restore_tracking_uri_on_success_or_failure(
    dataset_version, fake_mlflow, monkeypatch, phase, initial
):
    key = "MLFLOW_TRACKING_URI"
    if initial is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, initial)
    module = sys.modules["mlflow"]
    settings = []

    def change(uri):
        settings.append(uri)
        if uri is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = uri

    monkeypatch.setattr(module, "is_tracking_uri_set", lambda: key in os.environ, raising=False)
    monkeypatch.setattr(module, "get_tracking_uri", lambda: os.environ.get(key), raising=False)
    monkeypatch.setattr(module, "set_tracking_uri", change)
    fake_mlflow.broken["at"] = phase
    train(dataset_version)
    assert len(settings) == 2 and settings[0].startswith("sqlite:") and settings[1] == initial
    assert os.environ.get(key) == initial

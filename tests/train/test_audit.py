"""训练、归档与追踪失败路径。"""

import sys

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.run import start_run
from pitchside_ads.models.card import read_card
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.exporter import ExportError, run_export
from pitchside_ads.train.metrics import append_epoch, read_metrics
from pitchside_ads.train.recipe import parse_recipe
from pitchside_ads.train.service import PreflightError, plan_rerun, plan_training, run_training


def plan(trainer="demo"):
    return plan_training(
        parse_recipe(
            {
                "dataset": "helmet",
                "trainer": trainer,
                "framework": {"epochs": 1},
                "tracking": {"mlflow": True},
            },
            name="audit",
            where="audit",
        )
    )


@pytest.mark.parametrize("phase", ["log_params", "log_metrics", "log_artifact"])
def test_tracking_failure_is_visible_and_closed(dataset_version, fake_mlflow, phase):
    fake_mlflow.broken["at"] = phase
    job = plan()
    with start_run("train", dataset="helmet", config=job.config) as run:
        run_training(job, run=run)
    info = read_json(run.dir / "run.json")
    assert info["status"] == "succeeded" and info["summary"]["tracking"] == "degraded"
    assert fake_mlflow.calls[-1] == ("end_run", (), {"status": "FAILED"})


def test_archive_failure_closes_tracking(dataset_version, fake_mlflow, monkeypatch):
    def broken(*args):
        raise OSError("archive failure")

    monkeypatch.setattr("pitchside_ads.train.service.write_card", broken)
    job = plan()
    with (
        pytest.raises(OSError, match="archive failure"),
        start_run("train", dataset="helmet", config=job.config) as run,
    ):
        run_training(job, run=run)
    assert fake_mlflow.calls[-1] == ("end_run", (), {"status": "FAILED"})
    assert read_json(run.dir / "run.json")["status"] == "failed"


def test_changed_pretrained_is_rejected(dataset_version, fake_mlflow, fake_ultralytics, workspace):
    weights = workspace / "models/pretrained/yolo11n.pt"
    weights.write_bytes(b"initial")
    job = plan("ultralytics")
    with start_run("train", dataset="helmet", config=job.config) as run:
        run_training(job, run=run)
    assert len(run.info["inputs"]["pretrained_sha256"]) == 64
    weights.write_bytes(b"changed")
    with pytest.raises(PreflightError) as err:
        plan_rerun(run.ref)
    assert "pretrained_sha256" in str(err.value.problems)


def test_task_mismatch_stops_before_training(
    dataset_version, fake_mlflow, fake_ultralytics, workspace, monkeypatch
):
    (workspace / "models/pretrained/yolo11n.pt").write_bytes(b"fixture")
    monkeypatch.setattr(sys.modules["ultralytics"].YOLO, "task", "obb", raising=False)
    job = plan("ultralytics")
    with (
        pytest.raises(ConfigError, match="任务"),
        start_run("train", dataset="helmet", config=job.config) as run,
    ):
        run_training(job, run=run)
    assert "train" not in fake_ultralytics


def test_segment_card_and_export_guard(dataset_version, fake_mlflow):
    job = plan()
    job.version.info["settings"]["task"] = "segment"
    with start_run("train", dataset="helmet", config=job.config) as run:
        run_training(job, run=run)
    card = read_card(run.dir)
    assert card.task == "segment"
    with pytest.raises(ExportError, match="segment"):
        run_export(ModelEntry(card, run.dir), "onnx")


def test_mask_metrics_survive_csv(tmp_path):
    output = tmp_path / "metrics.csv"
    append_epoch(output, {"epoch": 1, "mask_mAP50-95": 0.37, "seg_loss": 0.4})
    [row] = read_metrics(output)
    assert row["mask_mAP50-95"] == 0.37 and row["seg_loss"] == 0.4

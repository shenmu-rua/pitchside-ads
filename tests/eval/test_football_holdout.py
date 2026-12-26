"""正式测试凭据只在临时工作区中模拟，不接触比赛样本。"""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from odplatform.common.errors import ConfigError
from odplatform.common.fileio import read_json, write_json
from odplatform.common.fingerprint import fingerprint_of, hash_file
from odplatform.common.paths import run_dir
from odplatform.common.run import start_run
from odplatform.eval import football_holdout as gate
from odplatform.eval.football_selection import BOARD_GROUPS, LOGO_GROUPS, SEEDS

COMMIT = "a" * 40


def _setup(monkeypatch, dataset=gate.BOARD):
    name = dataset.partition("@")[0]
    task, prefix, stage, select = gate._RELEASES[dataset]
    groups = BOARD_GROUPS if task == "board" else LOGO_GROUPS
    rows = []
    for group in groups:
        for seed in SEEDS:
            suffix = f"20261226-120000-{len(rows):04x}"
            row = {
                "group": group,
                "seed": seed,
                "primary": 0.6,
                "secondary": 0.5,
                "model": f"{name}/train/{suffix}",
                "threshold": 0.35,
                "calibration": f"{name}/{stage}/{suffix}",
                "mlflow_run": suffix,
                "dataset_fp": "data",
                "split_fp": "split",
                "weights_sha256": suffix,
            }
            frozen = {**row, "dataset": dataset, "thresholds_from": row["calibration"]}
            path = run_dir(stage, suffix, name) / "metrics.json"
            write_json(path, frozen)
            row["metrics_sha256"] = hash_file(path)
            rows.append(row)
            if len(rows) == 1:
                first = frozen
                winner = path
    stats = select(rows)
    doc = {
        "schema": "football-validation-choice-v1",
        "rows": rows,
        "statistics": stats,
        "selected": dict(rows[0]),
        "dataset": dataset,
        "task": task,
        "checkpoints_read": True,
        "fingerprint": fingerprint_of({"rows": rows, "selection": stats}),
    }

    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return COMMIT
        assert args == ("show", f"{COMMIT}:docs/{prefix}-choice.json")
        return json.dumps(doc)

    monkeypatch.setattr(gate, "_git", git)
    return SimpleNamespace(doc=doc, frozen=first, path=winner, name=name, stage=stage)


def _run(run, dataset):
    run.info["code"] = {"dirty": False, "git_commit": COMMIT[:7]}
    run.add_input("dataset", dataset)
    run.add_input("calibration", "fake")


@pytest.mark.parametrize(
    "dataset,stage",
    [(gate.BOARD, "mask-eval"), (gate.LOGO, "obb-eval"), (gate.BOARD, "mask-negatives")],
)
def test_one_receipt_per_release_and_stage(workspace, monkeypatch, dataset, stage):
    fixture = _setup(monkeypatch, dataset)
    decision = gate.authorize(fixture.frozen, stage)
    other = gate.authorize(fixture.frozen, stage)
    assert decision == {"choice_fp": fixture.doc["fingerprint"], "choice_commit": COMMIT}
    with start_run(stage, dataset=fixture.name) as run:
        _run(run, dataset)
        gate.claim(run, decision)
        with pytest.raises(ConfigError, match="重复"):
            gate.claim(run, other)
    info = read_json(run.dir / "run.json")
    assert gate.audit(fixture.frozen, info) == decision
    with pytest.raises(ConfigError, match="禁止重复"):
        gate.authorize(fixture.frozen, stage)
    if stage == "mask-eval":
        assert gate.authorize(fixture.frozen, "mask-negatives") == decision
    receipt = gate._ticket(dataset, stage)
    write_json(receipt, {**read_json(receipt), "ref": "other"})
    with pytest.raises(ConfigError, match="凭据"):
        gate.audit(fixture.frozen, info)


@pytest.mark.parametrize(
    "field", ["calibration", "threshold", "weights_sha256", "model", "dataset_fp", "split_fp"]
)
def test_refuse_wrong_run_or_threshold(workspace, monkeypatch, field):
    fixture = _setup(monkeypatch)
    key = "thresholds_from" if field == "calibration" else field
    fixture.frozen[key] = "other"
    with pytest.raises(ConfigError):
        gate.authorize(fixture.frozen, fixture.stage)
    assert not gate._ticket(gate.BOARD, fixture.stage).exists()


@pytest.mark.parametrize(
    "drift",
    [
        "rows",
        "selected",
        "statistics",
        "fingerprint",
        "task",
        "dataset",
        "checkpoints_read",
        "metrics",
        "duplicate",
    ],
)
def test_choice_and_validation_are_bound(workspace, monkeypatch, drift):
    f = _setup(monkeypatch)
    if drift == "rows":
        f.doc["rows"].pop()
    elif drift == "selected":
        f.doc["selected"]["seed"] = 137
    elif drift == "metrics":
        write_json(f.path, {"changed": True})
    elif drift == "duplicate":
        rows = f.doc["rows"]
        rows[1]["model"] = rows[0]["model"]
        f.doc["fingerprint"] = fingerprint_of({"rows": rows, "selection": f.doc["statistics"]})
    else:
        f.doc[drift] = False
    with pytest.raises(ConfigError):
        gate.authorize(f.frozen, f.stage)


def test_unclean_or_different_revision_does_not_consume_ticket(workspace, monkeypatch):
    f = _setup(monkeypatch)
    decision = gate.authorize(f.frozen, f.stage)
    with start_run(f.stage, dataset=f.name) as run:
        _run(run, gate.BOARD)
        for code in (
            {"dirty": True, "git_commit": "a" * 7},
            {"dirty": False, "git_commit": "b" * 7},
        ):
            run.info["code"] = code
            with pytest.raises(ConfigError, match="干净"):
                gate.claim(run, decision)
        assert not gate._ticket(gate.BOARD, f.stage).exists()


def test_interrupted_prediction_keeps_receipt(workspace, monkeypatch):
    f = _setup(monkeypatch)
    decision = gate.authorize(f.frozen, f.stage)
    with pytest.raises(RuntimeError, match="推理中断"), start_run(f.stage, dataset=f.name) as run:
        _run(run, gate.BOARD)
        gate.claim(run, decision)
        raise RuntimeError("推理中断")
    with pytest.raises(ConfigError, match="禁止重复"):
        gate.authorize(f.frozen, f.stage)


@pytest.mark.skipif(not shutil.which("git"), reason="git unavailable")
def test_read_git_snapshot_ignores_mutable_copy(workspace, monkeypatch):
    with monkeypatch.context() as patch:
        f = _setup(patch)

    def git(*args):
        return subprocess.run(["git", *args], cwd=workspace, check=True, capture_output=True)

    git("init", "-q")
    path = workspace / "docs" / "soccernet-choice.json"
    write_json(path, f.doc)
    git("add", "--force", "docs/soccernet-choice.json")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    write_json(path, {"changed": True})
    assert gate.authorize(f.frozen, f.stage)["choice_fp"] == f.doc["fingerprint"]
    with pytest.raises(ConfigError, match="完整 Git"):
        gate._decision(f.frozen, "-n")
    with pytest.raises(ConfigError, match="Git"):
        gate._decision(f.frozen, "0" * 40)

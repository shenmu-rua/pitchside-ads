"""正式测试凭据只在临时工作区中模拟，不接触比赛样本。"""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import run_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.eval import football_holdout as gate
from pitchside_ads.eval.football_selection import (
    ALL_BOARD_GROUPS,
    ALL_LOGO_GROUPS,
    CONTEXT_GROUPS,
    PARENT_GROUPS,
    REFINEMENTS,
    SEEDS,
    context_conditions,
    light_conditions,
    logo_conditions,
)

COMMIT = "a" * 40


def _setup(monkeypatch, dataset=gate.BOARD):
    name = dataset.partition("@")[0]
    task, prefix, stage, select = gate._RELEASES[dataset]
    groups = ALL_BOARD_GROUPS if task == "board" else ALL_LOGO_GROUPS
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
            if task == "logo":
                if "_proto_" in group:
                    row["projection_before"] = [str(i) * 64 for i in (1, 2, 3)]
                    row["projection_after"] = [str(i) * 64 for i in (4, 5, 6)]
                count = int("_window_" in group)
                row["sampling"] = {
                    **logo_conditions(group),
                    "eligible": count,
                    "windows": count,
                    "excluded_boxes": count,
                }
            if group == "boundary":
                row["mask_ratio"] = 4
            if group in CONTEXT_GROUPS:
                row.update(context_conditions(group))
            if group == "fullhd":
                row.update(
                    {
                        "imgsz": 1920,
                        "phase": True,
                        "degrees": 4.0,
                        "fragment_gain": 2.0,
                        "background_gain": 0.0,
                    }
                )
            if group == "light":
                row.update(imgsz=1536, local_exposure=light_conditions(seed, "a" * 64))
            if group in PARENT_GROUPS:
                parent = next(p for p in rows if p["group"] == "union" and p["seed"] == seed)
                row.update(parent=parent["model"], parent_sha256=parent["weights_sha256"])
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


def _other_head(monkeypatch, fixture):
    original = gate._git
    other = "b" * 40

    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return other
        if args == ("show", f"{other}:docs/soccernet-choice.json"):
            return json.dumps(fixture.doc)
        return original(*args)

    monkeypatch.setattr(gate, "_git", git)
    return other


@pytest.mark.parametrize("first", ["mask-eval", "mask-negatives"])
def test_same_board_choice_across_different_commits(workspace, monkeypatch, first):
    f = _setup(monkeypatch)
    second = "mask-negatives" if first == "mask-eval" else "mask-eval"
    a = gate.authorize(f.frozen, first)
    with start_run(first, dataset=f.name) as one:
        _run(one, gate.BOARD)
        gate.claim(one, a)
    later = _other_head(monkeypatch, f)
    b = gate.authorize(f.frozen, second)
    assert a["choice_fp"] == b["choice_fp"] and a["choice_commit"] != b["choice_commit"]
    with start_run(second, dataset=f.name) as two:
        _run(two, gate.BOARD)
        two.info["code"]["git_commit"] = later[:7]
        gate.claim(two, b)
    assert gate.audit(f.frozen, one.info) == a
    assert gate.audit(f.frozen, two.info) == b
    peer = gate._ticket(gate.BOARD, second)
    write_json(peer, {**read_json(peer), "choice_fp": "drift"})
    with pytest.raises(ConfigError, match="选模"):
        gate.audit(f.frozen, one.info)


@pytest.mark.parametrize("first", ["mask-eval", "mask-negatives"])
@pytest.mark.parametrize("change", ["loser", "model", "threshold"])
def test_board_stages_bind_full_choice_before_access_and_claim(
    workspace, monkeypatch, first, change
):
    f = _setup(monkeypatch)
    second = "mask-negatives" if first == "mask-eval" else "mask-eval"
    first_choice = gate.authorize(f.frozen, first)
    later = _other_head(monkeypatch, f)
    rows = f.doc["rows"]
    frozen = f.frozen.copy()
    if change == "loser":
        rows[-1]["mlflow_run"] = "unselected-run-changed"
    else:
        row = rows[0]
        if change == "model":
            row["model"] = f"{f.name}/train/20261226-120059-abcd"
            row["weights_sha256"] = "changed"
        else:
            row["threshold"] = 0.45
        suffix = "20261226-120059-abcd"
        row["calibration"] = f"{f.name}/mask-eval/{suffix}"
        frozen.update(row, thresholds_from=row["calibration"])
        path = run_dir("mask-eval", suffix, f.name) / "metrics.json"
        write_json(path, frozen)
        row["metrics_sha256"] = hash_file(path)
        f.doc["selected"] = row.copy()
    f.doc["fingerprint"] = fingerprint_of({"rows": rows, "selection": f.doc["statistics"]})
    pending = gate.authorize(frozen, second)
    assert first_choice["choice_fp"] != pending["choice_fp"]
    with start_run(first, dataset=f.name) as one:
        _run(one, gate.BOARD)
        gate.claim(one, first_choice)
    with pytest.raises(ConfigError, match="选模"):
        gate.authorize(frozen, second)
    with start_run(second, dataset=f.name) as two:
        _run(two, gate.BOARD)
        two.info["code"]["git_commit"] = later[:7]
        with pytest.raises(ConfigError, match="选模"):
            gate.claim(two, pending)
    assert not gate._ticket(gate.BOARD, second).exists()


def test_legacy_board_receipt_binds_choice_without_shared_file(workspace, monkeypatch):
    f = _setup(monkeypatch)
    decision = gate.authorize(f.frozen, f.stage)
    prior = gate._ticket(gate.BOARD, "mask-negatives")
    receipt = {"ref": "earlier", **decision}
    write_json(prior, receipt)
    assert gate.authorize(f.frozen, f.stage) == decision
    write_json(prior, {**receipt, "choice_fp": "drift"})
    with pytest.raises(ConfigError, match="选模"):
        gate.authorize(f.frozen, f.stage)


def test_concurrent_board_claims_cannot_freeze_different_choices(workspace, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    f = _setup(monkeypatch)
    barrier = Barrier(2)

    def attempt(stage):
        gate._ticket(gate.BOARD, stage).parent.mkdir(parents=True, exist_ok=True)
        decision = {"choice_fp": fingerprint_of(stage), "choice_commit": COMMIT}
        run = SimpleNamespace(
            ref=stage,
            stage=stage,
            info={
                "inputs": {"dataset": gate.BOARD},
                "code": {"dirty": False, "git_commit": COMMIT},
            },
            add_input=lambda *args: None,
        )
        barrier.wait(timeout=5)
        try:
            gate.claim(run, decision)
        except ConfigError:
            return False
        return True

    stages = [f.stage, "mask-negatives"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(attempt, stages)) == 1
    assert sum(gate._ticket(gate.BOARD, stage).exists() for stage in stages) == 1


def test_cannot_freeze_mismatched_parent_even_with_updated_fingerprint(workspace, monkeypatch):
    f = _setup(monkeypatch)
    rows = f.doc["rows"]
    refinements = [r for r in rows if r["group"] in REFINEMENTS]
    refinements[-1]["parent_sha256"] = refinements[-2]["parent_sha256"]
    f.doc["fingerprint"] = fingerprint_of({"rows": rows, "selection": f.doc["statistics"]})
    with pytest.raises(ConfigError, match="父模型"):
        gate.authorize(f.frozen, f.stage)
    assert not gate._ticket(gate.BOARD, f.stage).exists()


@pytest.mark.parametrize(
    "key, value",
    [
        ("semantic_sha256", "0" * 64),
        ("phase", 1),
        ("imgsz", 960),
        ("degrees", 4.0),
        ("fusion", False),
        ("parent", "unplanned"),
    ],
)
def test_context_source_and_geometry_are_bound_to_holdout(workspace, monkeypatch, key, value):
    f = _setup(monkeypatch)
    rows = f.doc["rows"]
    row = next(r for r in rows if r["group"] == "fusion_tilt")
    row[key] = value
    f.doc["fingerprint"] = fingerprint_of({"rows": rows, "selection": f.doc["statistics"]})
    with pytest.raises(ConfigError, match="整图语义"):
        gate.authorize(f.frozen, f.stage)
    assert not gate._ticket(gate.BOARD, f.stage).exists()


def test_logo_rechecks_window_counts_even_after_rehash(workspace, monkeypatch):
    fixture = _setup(monkeypatch, gate.LOGO)
    doc = fixture.doc
    row = next(r for r in doc["rows"] if r["group"] == "strip_window_n8")
    row["sampling"]["windows"] = 0
    doc["fingerprint"] = fingerprint_of({"rows": doc["rows"], "selection": doc["statistics"]})
    with pytest.raises(ConfigError, match="标志子窗"):
        gate.authorize(fixture.frozen, fixture.stage)
    assert not gate._ticket(gate.LOGO, fixture.stage).exists()


def test_original_21_logo_candidates_cannot_authorize_after_adding_prototypes(
    workspace, monkeypatch
):
    fixture = _setup(monkeypatch, gate.LOGO)
    assert len(fixture.doc["rows"]) == 33
    fixture.doc["rows"] = fixture.doc["rows"][:21]
    with pytest.raises(ConfigError, match="缺少验证结果"):
        gate.authorize(fixture.frozen, fixture.stage)
    assert not gate._ticket(gate.LOGO, fixture.stage).exists()


@pytest.mark.parametrize("win", [True, False])
def test_dense_holdout_binds_both_pairs_and_explicit_policy(workspace, monkeypatch, win):
    from pitchside_ads.eval.football_selection import finalize_selection, select_board_protocol

    fixture = _setup(monkeypatch)
    doc = fixture.doc
    original = [x for x in doc["rows"] if x["group"] == "union"]
    derived = []
    for i, row in enumerate(original):
        row.update(primary=0.83, validation_commit=COMMIT[:7])
        derived.append(
            {
                **row,
                "calibration": f"{fixture.name}/{fixture.stage}/20261226-122100-{i:04x}",
                "primary": 0.84 if win else 0.834,
                "hflip": True,
                "metrics_sha256": f"mirror-{i}",
            }
        )
    training = select_board_protocol(doc["rows"])
    assert training["selected_group"] == "union"
    report = {
        **(derived[0] if win else original[0]),
        "dataset": gate.BOARD,
        "params": {"hflip": True} if win else {},
    }
    report["thresholds_from"] = report["calibration"]
    chosen = derived[0] if win else original[0]
    path = (
        run_dir(fixture.stage, report["calibration"].split("/")[-1], fixture.name) / "metrics.json"
    )
    write_json(path, report)
    chosen["metrics_sha256"] = hash_file(path)
    stats, best, fp = finalize_selection(doc["rows"], training, derived)
    assert best == chosen
    doc.update(hflip=derived, statistics=stats, selected=dict(best), fingerprint=fp)
    assert gate.authorize(report, fixture.stage)["choice_fp"] == fp
    for wrong in ({"hflip": 1}, {"hflip": False}, {} if win else {"hflip": True}):
        with pytest.raises(ConfigError, match="镜像"):
            gate.authorize({**report, "params": wrong}, fixture.stage)
    derived[1]["metrics_sha256"] = "changed"
    with pytest.raises(ConfigError, match="选模结果"):
        gate.authorize(report, fixture.stage)
    del doc["hflip"]
    with pytest.raises(ConfigError, match="镜像"):
        gate.authorize(report, fixture.stage)
    assert not gate._ticket(gate.BOARD, fixture.stage).exists()


@pytest.mark.parametrize(
    "key, value",
    [
        ("shadow", 0),
        ("skipped", 3200),
        ("glare", False),
        ("samples", 3200.0),
        ("source_sha256", "b" * 64),
        ("protocol", "v2"),
        ("imgsz", 960),
        ("seed", 137),
    ],
)
def test_light_stats_rechecked_at_holdout(workspace, monkeypatch, key, value):
    f = _setup(monkeypatch)
    rows = f.doc["rows"]
    row = next(r for r in rows if r["group"] == "light" and r["seed"] == 42)
    row["local_exposure"][key] = value
    f.doc["fingerprint"] = fingerprint_of({"rows": rows, "selection": f.doc["statistics"]})
    with pytest.raises(ConfigError, match="局部光照"):
        gate.authorize(f.frozen, f.stage)
    assert not gate._ticket(gate.BOARD, f.stage).exists()

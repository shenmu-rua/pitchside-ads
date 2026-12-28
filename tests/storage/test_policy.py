"""容量与可选保留策略只针对本夹具的独立合成工作区。"""

import json
import shutil
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.reset import trash
from pitchside_ads.reset.restore import restore
from pitchside_ads.storage import inputs, policy


def _tree(root):
    return {
        p.relative_to(root).as_posix(): (hash_file(p), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def _change(c, index, **fields):
    file = c.runs[index] / "model.json"
    write_json(file, {**read_json(file), **fields})


def _rank(c, **options):
    return policy.retain(c.ref, "iou", 1, **options)


def test_usage_and_suggestions(copies):
    c = copies
    _change(c, 1, aliases=["current"])
    report = c.ws / "runs/board/eval/trial"
    report.mkdir(parents=True)
    (report / "result.txt").write_bytes(b"metric")
    before = _tree(c.ws)
    result = policy.usage()
    assert _tree(c.ws) == before
    assert result["run_logical_bytes"] == sum(
        p.stat().st_size for p in (c.ws / "runs").rglob("*") if p.is_file()
    )
    assert {r["stage"] for r in result["rows"]} == {"train", "eval"}
    assert [r["run_id"] for r in result["suggestions"][0]["runs"]] == [c.ids[0], c.ids[2]]
    assert not policy.usage("other")["rows"]
    _change(c, 0, aliases=["staging"])
    assert not policy.usage("board")["suggestions"]


def test_estimate_and_cli(copies, monkeypatch):
    c = copies
    before = _tree(c.ws)
    full = policy.preflight(c.ref, copies=2)
    temp = policy.preflight(c.ref, train_val=True)
    assert full["bytes_per_copy"] == sum(
        p.stat().st_size for p in c.export.rglob("*") if p.is_file()
    )
    assert temp["bytes_per_copy"] < full["bytes_per_copy"]
    assert full["required_bytes"] == 2 * (full["bytes_per_copy"] + 4096 * full["files_per_copy"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    result = CliRunner().invoke(cli, ["storage", "preflight", c.ref])
    assert result.exit_code == 1 and "shortfall_bytes" in result.output
    assert _tree(c.ws) == before


def test_protect_ties_and_direction(copies):
    c = copies
    assert len(_rank(c)["move"]) == 2
    assert all(c.ids[0] not in rel for rel in _rank(c, lower=True)["move"])
    _change(c, 1, metrics={"iou": 0.8})
    assert _rank(c)["move"] == ["runs/board/train/" + c.ids[0]]
    _change(c, 0, metrics={})
    report = _rank(c)
    assert not report["move"] and report["not_ranked"][0]["run_id"] == c.ids[0]


@pytest.mark.parametrize(
    "kind",
    [
        "alias",
        "paper",
        "config",
        "export",
        "threshold",
        "pin",
        "other_card",
        "other_run",
        "task",
        "classes",
        "manual",
        "archive",
    ],
)
def test_keep_references(copies, kind):
    c = copies
    options = {}
    if kind == "alias":
        _change(c, 0, aliases=["stable"])
    elif kind == "paper":
        (c.ws / "docs").mkdir()
        (c.ws / "docs/results.md").write_text(c.ids[0], encoding="utf-8")
    elif kind == "config":
        (c.ws / "configs/study.yaml").write_text(c.ids[0], encoding="utf-8")
    elif kind == "export":
        _change(c, 0, exports=[{"format": "onnx"}])
    elif kind == "threshold":
        _change(c, 0, thresholds={"board": 0.7})
    elif kind == "pin":
        _change(c, 0, pinned=True)
    elif kind == "other_card":
        _change(c, 2, previous_model="board/train/" + c.ids[0])
    elif kind == "other_run":
        path = c.ws / "runs/board/eval/derived"
        path.mkdir(parents=True)
        write_json(path / "run.json", {"model": "board/train/" + c.ids[0]})
    elif kind == "task":
        _change(c, 0, task="obb")
    elif kind == "classes":
        _change(c, 0, classes=["other"])
    elif kind == "manual":
        options["protect"] = [c.ids[0]]
    elif kind == "archive":
        token = inputs.archive(c.ref, c.ids)["sha256"]
        inputs.archive(c.ref, c.ids, apply=token)
    before = _tree(c.ws)
    assert not any(c.ids[0] in row for row in _rank(c, **options)["move"])
    assert _tree(c.ws) == before


def test_explicit_permissions_and_restore(copies):
    c = copies
    before = _tree(c.ws / "runs")
    plan = _rank(c)
    with pytest.raises(PitchsideError):
        _rank(c, apply=plan["sha256"])
    with pytest.raises(PitchsideError):
        _rank(c, allow=[c.ids[0]], apply=plan["sha256"])
    assert not trash.list_trash() and _tree(c.ws / "runs") == before
    allow = [c.ids[0]]
    approved = _rank(c, allow=allow)
    done = _rank(c, allow=allow, apply=approved["sha256"])
    assert done["applied"] and done["reclaimed_bytes"] == 0
    assert not c.runs[0].exists() and all(f.exists() for f in c.runs[1:])
    restore(done["trash_id"], command="synthetic")
    assert not trash.list_trash() and _tree(c.ws / "runs") == before


def test_alias_changed_under_lock(copies, monkeypatch):
    c = copies
    allow = [c.ids[0]]
    plan = _rank(c, allow=allow)
    old = policy.move_to_trash

    def change(*args, **kwargs):
        _change(c, 0, aliases=["new"])
        return old(*args, **kwargs)

    monkeypatch.setattr(policy, "move_to_trash", change)
    with pytest.raises(PitchsideError):
        _rank(c, allow=allow, apply=plan["sha256"])
    assert not trash.list_trash() and all(r.is_dir() for r in c.runs)


def test_cli_retention_dry_run(copies):
    c = copies
    before = _tree(c.ws)
    result = CliRunner().invoke(cli, ["storage", "retain", c.ref, "--metric", "iou", "--keep", "1"])
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.output)["move"]) == 2
    assert _tree(c.ws) == before


@pytest.mark.parametrize(
    "name", ["framework/missing.pt", "../other.pt", "framework/../../file", "framework/dir:bad"]
)
def test_invalid_model_entry_is_protected(copies, name):
    _change(copies, 0, weights={"best": name})
    assert all(copies.ids[0] not in row for row in _rank(copies)["move"])


@pytest.mark.parametrize(
    "inputs",
    [
        {"keep": 0},
        {"keep": True},
        {"keep": -1},
        {"metric": ""},
        {"allow": ["../run"]},
        {"protect": ["latest"]},
        {"lower": 1},
    ],
)
def test_invalid_policy(copies, inputs):
    args = {"ref": copies.ref, "metric": "iou", "keep": 1, **inputs}
    with pytest.raises(PitchsideError):
        policy.retain(**args)
    assert not trash.list_trash()

"""完整实验清单的选择约束。纯合成替身，不执行真实实验或测试推理。"""

import importlib
from pathlib import Path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.eval.football_selection import (
    CONTEXT_GROUPS,
    SEEDS,
    context_conditions,
    light_conditions,
    logo_conditions,
)


@pytest.fixture
def selector(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("select_football")


def manifest(selector, task="board"):
    return {
        "task": task,
        "groups": {
            group: [f"{group}/{seed}" for seed in reversed(SEEDS)]
            for group in selector.DATA[task][2]
        },
    }


def _fake(task, group, ref, trusted):
    seed = int(ref.split("/")[-1])
    count = int("_window_" in group)
    return {
        "seed": seed,
        **(
            {
                "sampling": {
                    **logo_conditions(group),
                    "eligible": count,
                    "windows": count,
                    "excluded_boxes": count,
                }
            }
            if task == "logo"
            else {}
        ),
        **(
            {
                "projection_before": [str(x) * 64 for x in (1, 2, 3)],
                "projection_after": [str(x) * 64 for x in (4, 5, 6)],
            }
            if "_proto_" in group
            else {}
        ),
        "group": group,
        **(
            {
                "imgsz": 1920,
                "phase": True,
                "degrees": 4.0,
                "fragment_gain": 2.0,
                "background_gain": 0.0,
            }
            if group == "fullhd"
            else {}
        ),
        **(
            {"imgsz": 1536, "local_exposure": light_conditions(seed, "a" * 64)}
            if group == "light"
            else {}
        ),
        "model": f"model/{ref}",
        "weights_sha256": f"weight/{ref}",
        **(
            context_conditions(group)
            if group in CONTEXT_GROUPS
            else {
                "parent": f"model/union/{seed}",
                "parent_sha256": f"weight/union/{seed}",
            }
        ),
        "mlflow_run": f"tracking/{ref}",
        "mask_ratio": 2 if group in ("ratio2", "boundary") else 4,
        "primary": 0.75 if group in ("ratio2", "rotation") else 0.6,
        "secondary": 0.63,
        "threshold": 0.2,
        "dataset_fp": "a",
        "split_fp": "b",
        "lock": "c",
    }


@pytest.mark.parametrize("task,chosen", [("board", "ratio2"), ("logo", "rotation")])
def test_choice_is_canonical_and_uses_verified_seeds(selector, monkeypatch, task, chosen):
    monkeypatch.setattr(selector, "_read_candidate", _fake)
    sample = manifest(selector, task)
    result = selector.choose(sample)
    assert result["selected"]["group"] == chosen and result["selected"]["seed"] == 42
    assert result["dataset"] == selector.DATA[task][0]
    assert result["checkpoints_read"] is False
    for runs in sample["groups"].values():
        runs.reverse()
    assert selector.choose(sample) == result


@pytest.mark.parametrize("case", ["field", "task", "missing", "extra", "duplicate", "short", "bad"])
def test_reject_malformed_manifest_before_io(selector, case):
    sample = manifest(selector)
    groups = sample["groups"]
    if case == "field":
        sample["winner"] = "union"
    elif case == "task":
        sample["task"] = []
    elif case == "missing":
        del groups["ratio2"]
    elif case == "extra":
        groups["cherry_picked"] = []
    elif case == "duplicate":
        groups["boundary"] = groups["ratio2"]
    elif case == "bad":
        groups["ratio4"][0] = 0
    else:
        groups["ratio4"].pop()
    with pytest.raises(ConfigError):
        selector.choose(sample)


@pytest.mark.parametrize(
    "drift", ["model", "mlflow_run", "lock", "dataset_fp", "split_fp", "mask_ratio"]
)
def test_reject_unpaired_or_recycled_experiments(selector, monkeypatch, drift):
    def bad(task, group, ref, trusted):
        result = _fake(task, group, ref, trusted)
        if drift in ("model", "mlflow_run"):
            result[drift] = "repeated"
        elif group == "boundary":
            result[drift] = 4 if drift == "mask_ratio" else "changed"
        return result

    monkeypatch.setattr(selector, "_read_candidate", bad)
    with pytest.raises(ConfigError):
        selector.choose(manifest(selector))


def test_decline_test_run_before_loading_prediction_or_weights(workspace, selector, monkeypatch):
    ref = "football-board-sn/mask-eval/20261226-214656-bbbb"
    folder = selector._folder(ref, "football-board-sn", "mask-eval")
    write_json(folder / "run.json", {"summary": {"part": "test"}, "status": "succeeded"})
    monkeypatch.setattr(selector, "verify_evaluation", lambda _: pytest.fail("不应加载测试归档"))
    with pytest.raises(ConfigError, match="验证运行"):
        selector._read_candidate("board", "union", ref, False)
    for other in (
        "../x",
        ref.replace("mask-eval", "train"),
        ref.replace("football-board-sn", "other"),
    ):
        with pytest.raises(ConfigError, match="完整引用"):
            selector._read_candidate("board", "union", other, False)


@pytest.mark.parametrize(
    ("group", "size", "phase", "fragment", "background", "degrees"),
    [
        ("tune", 960, False, 0, 0, 4),
        ("phase", 960, True, 0, 0, 4),
        ("large", 1536, False, 0, 0, 4),
        ("light", 1536, False, 0, 0, 4),
        ("detail", 1536, True, 0, 0, 4),
        ("fragments", 1536, True, 2, 0, 4),
        ("fullhd", 1920, True, 2, 0, 4),
        ("background", 1536, True, 0, 4, 4),
        ("joint", 1536, True, 2, 4, 4),
        ("tilt", 1536, True, 0, 0, 6),
    ],
)
def test_frozen_refinement_conditions(
    workspace, selector, group, size, phase, fragment, background, degrees
):
    import shutil

    shutil.copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    parent = dict(parent="football-board-sn/train/20261226-120000-1abc", parent_sha256="f" * 64)
    config, _ = selector._recipe(group, 137, None, parent=parent)
    extra = {"local_exposure": True} if group == "light" else {}
    assert config["trainer"]["params"] == {"model": "yolo11s-seg.pt", **parent, **extra}
    fields = config["framework"]
    assert fields["seed"] == 137 and fields["epochs"] == 32
    assert fields["imgsz"] == size and fields["phase"] is phase
    assert fields["fragment_gain"] == fragment and fields["background_gain"] == background
    assert fields["degrees"] == degrees and fields["edge_gain"] == 0
    assert selector._validation_params("board", group) == dict(device="0", imgsz=size)
    with pytest.raises(ConfigError, match="父训练"):
        selector._recipe(group, 137, None)


def test_short_accumulation_and_original_have_the_same_geometry(workspace, selector):
    import shutil

    pytest.importorskip("ultralytics")
    shutil.copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    for base in ("default", "rotation", "strip"):
        a, _ = selector._recipe(base, 2026, None)
        b, _ = selector._recipe(base + "_n8", 2026, None)
        assert a["trainer"] == b["trainer"] and a["trainer"]["params"]["optimizer_trace"]
        assert a["framework"]["nbs"] == 64 and b["framework"]["nbs"] == 8
        for key in ("degrees", "mosaic", "close_mosaic", "seed", "epochs", "batch", "imgsz"):
            assert a["framework"][key] == b["framework"][key]


@pytest.mark.parametrize(
    "group,size,phase,degrees,fusion",
    [
        ("native", 1536, True, 4.0, False),
        ("native_tilt", 1536, True, 6.0, False),
        ("fusion", 960, False, 4.0, True),
        ("fusion_native", 1536, True, 4.0, True),
        ("fusion_tilt", 1536, True, 6.0, True),
    ],
)
def test_independent_context_recipe(workspace, selector, group, size, phase, degrees, fusion):
    import shutil

    shutil.copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    base, _ = selector._recipe("union", 2026, None)
    config, _ = selector._recipe(group, 2026, None)
    assert config["trainer"]["name"] == "board-context"
    assert config["trainer"]["params"] == {"model": "yolo11s-seg.pt", "fusion": fusion}
    assert config["framework"] == {
        **base["framework"],
        "phase": phase,
        "degrees": degrees,
        "imgsz": size,
    }
    assert selector._validation_params("board", group) == dict(device="0", imgsz=size)
    with pytest.raises(ConfigError, match="父权重"):
        selector._recipe(group, 2026, None, parent={"parent": "unplanned"})


def test_window_recipe_changes_only_donor_sampling(workspace, selector):
    import shutil

    pytest.importorskip("ultralytics")
    shutil.copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    control, fp = selector._recipe("strip_n8", 137, None)
    window, fp2 = selector._recipe("strip_window_n8", 137, None)
    assert fp != fp2
    assert window["trainer"]["params"].pop("logo_window") is True
    assert window == control


@pytest.mark.parametrize(
    "field",
    [
        "nonzero_lr_steps",
        "steps",
        "tail_batches",
        "stacked",
        "window_donors",
        "eligible",
        "windows",
        "excluded_boxes",
        "pure_single_steps",
    ],
)
def test_wrong_sampling_never_freezes(selector, monkeypatch, field):
    def bad(task, group, ref, trusted):
        result = _fake(task, group, ref, trusted)
        if group == "strip_window_n8":
            result["sampling"][field] = False if field == "tail_batches" else 0
        return result

    monkeypatch.setattr(selector, "_read_candidate", bad)
    with pytest.raises(ConfigError, match="标志"):
        selector.choose(manifest(selector, "logo"))


@pytest.mark.parametrize("geometry", ["default", "rotation", "strip", "strip_window"])
def test_projection_changes_only_starting_head_and_keeps_recipe_fingerprint(
    workspace, selector, geometry
):
    import shutil

    pytest.importorskip("ultralytics")
    shutil.copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    base, fp = selector._recipe(geometry + "_n8", 137, None)
    proto, fp2 = selector._recipe(geometry + "_proto_n8", 137, None)
    assert proto["trainer"]["params"].pop("logo_prototype") is True
    assert base == proto and fp == fp2


@pytest.mark.parametrize(
    "field",
    [
        "projection_before",
        "projection_after",
        "prototype_forwards",
        "prototype_targets",
        "prototype_parameters",
    ],
)
def test_projection_record_must_be_consistent_across_all_geometries(selector, monkeypatch, field):
    def changed(task, group, ref, trusted):
        candidate = _fake(task, group, ref, trusted)
        if group == "strip_window_proto_n8" and candidate["seed"] == 2026:
            if field.startswith("projection_"):
                candidate[field][2] = "e" * 64
            else:
                candidate["sampling"][field] += 1
        return candidate

    monkeypatch.setattr(selector, "_read_candidate", changed)
    with pytest.raises(ConfigError):
        selector.choose(manifest(selector, "logo"))


def _mirror(task, group, ref, trusted, *, hflip=False):
    seed = int(ref.split("/")[-1])
    row = _fake(task, group, f"{group}/{seed}", trusted)
    row.update(calibration=ref, metrics_sha256=f"metrics-{ref}", validation_commit="1234567")
    if group == "union":
        row["primary"] = 0.83
    if hflip:
        row.update(hflip=True, primary=0.85 if seed == 137 else 0.84)
    return row


def test_mirror_prescreen_is_never_a_freeze(selector, monkeypatch):
    monkeypatch.setattr(selector, "_read_candidate", _mirror)
    data = manifest(selector)
    preview = selector.choose(data, training_only=True)
    assert preview["schema"] == "football-training-shortlist-v1"
    assert "selected" not in preview and "fingerprint" not in preview
    assert [x["seed"] for x in preview["candidates"]] == list(SEEDS)
    with pytest.raises(ConfigError, match="三份"):
        selector.choose(data)
    data["hflip"] = [f"second/{s}" for s in SEEDS]
    with pytest.raises(ConfigError, match="初选"):
        selector.choose(data, training_only=True)
    doc = selector.choose(data)
    assert doc["statistics"]["selected_group"] == "union"
    assert doc["statistics"]["training_seed"] == 42
    assert doc["statistics"]["selected_seed"] == 137
    assert doc["selected"]["calibration"] == "second/137" and doc["selected"]["hflip"] is True
    assert doc["statistics"]["inference"]["selected_group"] == "hflip"
    assert len(doc["rows"]) == len(selector.DATA["board"][2]) * 3 and len(doc["hflip"]) == 3
    data["hflip"].reverse()
    assert selector.choose(data) == doc


@pytest.mark.parametrize(
    "key,value",
    [
        ("threshold", 0.026),
        ("hflip", 1),
        ("seed", 42.0),
        ("calibration", "union/42"),
        ("model", "x"),
        ("weights_sha256", "wrong"),
        ("mlflow_run", "wrong"),
        ("training_commit", "wrong"),
        ("metrics_sha256", "metrics-union/42"),
        ("lock", "bad"),
        ("dataset_fp", "wrong"),
        ("split_fp", "wrong"),
        ("imgsz", 960),
    ],
)
def test_mirror_refuses_cross_training_even_without_test_io(selector, monkeypatch, key, value):
    def bad(*args, **kwargs):
        result = _mirror(*args, **kwargs)
        if result.get("hflip") and result["seed"] == 42:
            result[key] = value
        return result

    monkeypatch.setattr(selector, "_read_candidate", bad)
    data = manifest(selector)
    data["hflip"] = [f"second/{s}" for s in SEEDS]
    with pytest.raises(ConfigError, match="镜像"):
        selector.choose(data)


@pytest.mark.parametrize("task", ["logo", "board"])
def test_never_mirror_an_instance_model(selector, monkeypatch, task):
    monkeypatch.setattr(selector, "_read_candidate", _fake)
    data = manifest(selector, task)
    data["hflip"] = [f"second/{s}" for s in SEEDS]
    with pytest.raises(ConfigError, match="镜像"):
        selector.choose(data)

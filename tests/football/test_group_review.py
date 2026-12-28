"""汇总工具的合成测试桩，只在临时工作区构造指标和评估输入，不运行模型。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json, write_jsonl
from pitchside_ads.common.paths import run_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.config import parse_dataset_config
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.pipeline import prepare
from pitchside_ads.eval.metrics import evaluate
from pitchside_ads.eval.service import EvalParams, comparable_fingerprint
from pitchside_ads.football.registry import STAGES
from pitchside_ads.models.prediction import Detection


@pytest.fixture
def cup(workspace):
    root = workspace / "demo"
    root.mkdir()
    rows = []
    for i in range(6):
        name = f"g{i}/x.png"
        (root / f"g{i}").mkdir()
        Image.new("RGB", (32, 24), (20 * i, 90, 40)).save(root / name)
        rows.append(Sample(name, 32, 24, "labeled", (Obj("board", Box(1, 1, 12, 12)),)))
    WRITERS.get("voc")(rows, workspace / "data" / "raw" / "cup", images=root, classes=("board",))
    return "cup"


def _record(dataset, method="kfold", fold=0, *, conf=0.001):
    if method == "kfold":
        params = {"folds": 3, "fold": fold, "fold_map": [[f"g{i}", i % 3] for i in range(6)]}
    elif method == "match-scene":
        params = {
            "scenes": [
                ["g0", "day", "train"],
                ["g1", "day", "train"],
                ["g2", "day", "val"],
                ["g3", "day", "test"],
                ["g4", "night", "test"],
                ["g5", "night", "test"],
            ]
        }
    else:
        params = {
            "windows": [
                [f"g{i}", f"2026-01-0{i + 1}T12:00:00Z", f"2026-01-0{i + 1}T13:00:00Z"]
                for i in range(6)
            ],
            "val_from": "2026-01-03T00:00:00Z",
            "test_from": "2026-01-05T00:00:00Z",
        }
    cfg = parse_dataset_config(
        {
            "name": dataset,
            "classes": ["board"],
            "source": {"format": "voc", "dir": dataset},
            "split": {"method": method, "params": params},
        },
        name=dataset,
        where="test",
    )
    with start_run("data", dataset=dataset) as run:
        v = prepare(cfg, run=run).version
    selected = [s for s in v.samples() if s.id in v.split().ids("test")]
    # 仅构造通用 eval 格式，演示各类错误门禁。测试桩不会进入模型归档。
    model = SimpleNamespace(card=SimpleNamespace(simulated=False, imgsz=128))
    target = SimpleNamespace(version=v, part="test", model=model, samples=selected)
    options = EvalParams(conf=conf)
    protocol = comparable_fingerprint(target, options)
    found = {
        s.id: [Detection("board", 0.8, 1, 1, 12, 12)]
        if (fold != 1 and (method != "match-scene" or s.id.startswith("g3/")))
        else []
        for s in selected
    }
    metric = evaluate(selected, found, ["board"])
    metric.update(
        model=f"fixture-{fold}",
        dataset=f"{dataset}@{v.version}",
        part="test",
        predictor="fixture",
        geometry="horizontal_box",
        simulated=False,
        task="detect",
        params=options.resolved(target),
        comparable=protocol,
        overlap=None,
    )
    with start_run("eval", dataset=dataset) as run:
        for key in ("model", "dataset", "comparable"):
            run.add_input(key, metric[key])
        run.summary.update({key: metric[key] for key in ("images", "mAP50", "mAP50-95")})
        write_json(run.path("metrics.json"), metric)
        write_jsonl(
            run.path("predictions.jsonl"),
            [
                {"image": name, "detections": [d.to_dict() for d in dets]}
                for name, dets in found.items()
            ],
        )
    return run.run_id


def review(dataset, ids):
    return STAGES.get("group-review")()(dataset, ids)


def test_complete_folds_recomputed_and_evidence_checked(cup):
    ids = [_record(cup, fold=k) for k in range(3)]
    result = review(cup, ids[::-1])
    assert [x["fold"] for x in result["folds"]] == [0, 1, 2]
    for name in ("mAP50", "mAP50-95"):
        assert result["scores"][name]["mean"] == pytest.approx(2 / 3)
        assert result["scores"][name]["population_std"] == pytest.approx(2**0.5 / 3)
    for bad in (ids[:-1], [ids[0], ids[0], ids[2]]):
        with pytest.raises(ConfigError, match="缺折"):
            review(cup, bad)
    with pytest.raises(ConfigError, match="评估参数"):
        review(cup, [ids[0], ids[1], _record(cup, fold=2, conf=0.002)])
    path = run_dir("eval", ids[0], cup) / "predictions.jsonl"
    rows = read_jsonl(path)
    rows[0]["detections"] = []
    write_jsonl(path, rows)
    with pytest.raises(ConfigError, match="重算"):
        review(cup, ids)
    write_jsonl(path, rows[:1])
    with pytest.raises(ConfigError, match="完整覆盖"):
        review(cup, ids)


def test_scene_evaluates_independent_subsets(cup):
    key = _record(cup, "match-scene")
    result = review(cup, [key])
    assert result["scenes"]["day"]["mAP50"] == 1
    assert result["scenes"]["night"]["mAP50"] == 0
    assert result["scenes"]["day"]["images"] == 1 and result["scenes"]["night"]["images"] == 2
    path = run_dir("eval", key, cup) / "metrics.json"
    metric = read_json(path)
    write_json(path, {**metric, "simulated": True})
    with pytest.raises(ConfigError, match="真实"):
        review(cup, [key])


def test_time_and_no_holdout(cup):
    key = _record(cup, "match-time")
    result = review(cup, [key])
    assert result["overall"]["images"] == 2 and result["method"] == "match-time"
    for name in ("football-board-sn", "football-logo-ee"):
        with pytest.raises(ConfigError, match="预注册"):
            review(name, [key])
    with pytest.raises(ConfigError, match="编号"):
        review(cup, ["../bad"])

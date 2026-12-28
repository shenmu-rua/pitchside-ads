"""三种子标志的分组、归因和真实格式验证归档。只用合成图和预测。"""

import importlib
import json
from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml, write_yaml
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.eval.logo_errors import _assign, compare, diagnose, validation_transfer
from pitchside_ads.eval.logo_obb import _best_f1, _match, _summarize, evaluate_logo_obb
from pitchside_ads.models.card import write_card

pytest.importorskip("cv2")
HERE = Path(__file__).resolve()
pilot = run_path(str(HERE.with_name("test_logo_obb.py")))["pilot"]


def q(x):
    return (x, 2, x + 12, 2, x + 12, 6, x, 6)


def sample(name, xs):
    objs = tuple(Obj("logo", Box(x, 2, x + 12, 6), polygons=(q(x),)) for x in xs)
    return Sample(name, 192, 48, "labeled", objs)


def case(xs, dets, t):
    s = sample("val/01/01_0_1.png", xs)
    m, row = _match(s, [("logo", v, q(x)) for x, v in dets])
    _summarize([m], [row], t)
    return diagnose([row], {s.id: (s.width, s.height)}, t, 960)


def test_reasons_and_denominators():
    r = case([0, 36, 72, 108], [(0, 0.9), (0, 0.8), (42, 0.7), (150, 0.5), (72, 0.4)], 0.5)
    a = r["all"]
    assert (a["gt"], a["predictions"], a["tp50"], a["fn50"], a["fp50"]) == (4, 4, 1, 3, 3)
    assert a["fp_types"] == dict(duplicate=1, poor_localization=1, background=1)
    assert a["misses"] == dict(
        competition=0, below_threshold=1, poor_localization=1, no_nearby_active=1
    )
    assert a["mean_iou_tp50"] == 1
    assert r["games"]["1"] == a
    assert r["by_gt"]["angle_deg"]["lt5"]["gt"] == 4
    assert r["by_gt"]["angle_deg"]["ge15"]["recall50"] is None
    for bins in r["by_gt"].values():
        assert all(sum(z[k] for z in bins.values()) == a[k] for k in ("gt", "tp50", "fn50", "tp75"))
    assert not any("AP" in key for key in a)


def test_competition_and_iou_inclusive():
    r = case([0, 4], [(0, 0.9)], 0.9)
    assert r["all"]["misses"]["competition"] == 1
    assert r["all"]["precision50"] == 1 and r["all"]["recall50"] == 0.5
    a = case([0], [(4, 0.6)], 0.6)["all"]
    assert a["recall50"] == 1 and a["recall75"] == 0
    b = case([0], [], 0.5)["all"]
    assert b["precision50"] is None and b["recall50"] == 0 and b["mean_iou_tp50"] is None
    assert _assign([[0.5, 0.5]], 1, 0.5) == {1: 0}
    # 0.75 必须重新匹配，不能直接删除 0.50 中的弱匹配。
    assert _assign([[0.6], [0.9]], 2, 0.75) == {0: 1}


def test_seed_average_and_empty_bin():
    rs = {s: case([0], [(0, 0.6)] if s != 42 else [], 0.5) for s in SEEDS}
    out = compare(rs)
    assert out["all"]["gt_per_seed"] == 1
    assert out["all"]["recall50"]["mean"] == 2 / 3
    assert out["all"]["recall50"]["sample_sd"] == pytest.approx(1 / 3**0.5)
    assert out["by_gt"]["short_px"]["ge64"]["recall50"] is None
    with pytest.raises(ConfigError):
        compare({42: rs[42]})


def test_threshold_tie_and_global_score_order():
    s1 = sample("val/1/1_0_1.png", [0])
    s2 = sample("val/2/2_0_1.png", [0])
    # 阈值 0.8 和 0.6 都得到 F1 为 2/3，取较高阈值，AP 仍使用完整排序。
    m, r = _match(s1, [("logo", 0.8, q(0)), ("logo", 0.7, q(30)), ("logo", 0.7, q(60))])
    n, f = _match(s2, [("logo", 0.6, q(0))])
    threshold = _best_f1([m, n])
    metrics = _summarize([m, n], [r, f], threshold)
    assert threshold == 0.8 and metrics["AP50"] == pytest.approx((51 + 50 * 0.5) / 101)
    # 跨图同分的 AP 保留原图顺序，F1 以整组为单位。
    a, b = _match(s1, [("logo", 0.4, q(60))])
    c, d = _match(s2, [("logo", 0.4, q(0))])
    assert _best_f1([a, c]) == 0.4
    assert _summarize([a, c], [b, d], 0.4)["AP50"] == pytest.approx(51 * 0.5 / 101)
    assert _summarize([c, a], [d, b], 0.4)["AP50"] == pytest.approx(51 / 101)


def test_archive_end_to_end(pilot, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[2] / "scripts"))
    module = importlib.import_module("diagnose_logo")

    def init(self, path):
        self.names = {0: "logo"}

    monkeypatch.setattr(pilot.backend, "__init__", init)
    refs = []
    for seed in SEEDS:
        with start_run("train", dataset=module.DATASET) as run:
            card = deepcopy(pilot.card)
            card.ref = run.ref
            card.aliases = []
            run.path("best.pt").write_bytes(b"synthetic")
            config = run.dir / "config.yaml"
            write_yaml(
                config, {"dataset": card.dataset, "framework": {"seed": seed, "imgsz": card.imgsz}}
            )
            run.add_input("dataset", card.dataset)
            run.add_input("dataset_fp", card.dataset_fp)
            run.add_input("recipe_fp", "synthetic")
            write_card(run.dir, card)
        val = evaluate_logo_obb(card.ref, device="cpu")
        refs.append(val["ref"])
    out = module.run(refs)
    assert out["all"]["gt_per_seed"] == 1 and out["seeds"][42]["all"]["images"] == 2
    assert out["all"]["recall50"]["mean"] == 1.0
    assert list(out["games"]) == ["2"]
    assert out["seeds"][42]["transfer"]["transferred"] is None
    assert module.run(refs[::-1])["all"] == out["all"]
    json.dumps(out, allow_nan=False)
    with pytest.raises(ConfigError, match="三次不同"):
        module.run([refs[0], refs[0], refs[1]])
    held = evaluate_logo_obb(card.ref, part="test", calibration=refs[-1])
    with pytest.raises(ConfigError, match="验证运行"):
        module.run([held["ref"], *refs[:2]])
    cfg = read_yaml(config)
    cfg["framework"]["lr"] = 0.0003
    write_yaml(config, cfg)
    with pytest.raises(ConfigError, match="口径不一致"):
        module.run(refs)
    cfg["framework"]["seed"] = 42
    write_yaml(config, cfg)
    with pytest.raises(ConfigError, match="种子无效"):
        module.run(refs)
    assert len(pilot.calls) == 8


def _transfer_frame(game, score, extra=False):
    s = sample(f"val/{game}/{game}_9_1.png", [0])
    dets = [("logo", score, q(0))]
    if extra:
        dets.append(("logo", score, q(35)))
    return _match(s, dets)[1]


def test_transfer_does_not_use_the_held_game_and_preserves_ties():
    a = _transfer_frame("01", 0.9)
    b = _transfer_frame("2", 0.3, True)
    original = deepcopy([a, b])
    out = validation_transfer([b, a], 0.3)
    assert [a, b] == original
    assert out["pooled"]["F1"] == pytest.approx(4 / 5)
    assert out["folds"]["1"]["calibrated_on"] == ["2"]
    assert out["folds"]["1"]["threshold"] == 0.3
    assert out["folds"]["2"]["threshold"] == 0.9
    assert out["folds"]["2"]["transferred"]["tp"] == 0
    assert out["folds"]["2"]["transferred"]["precision"] is None
    assert out["folds"]["2"]["pooled"]["fp"] == 1
    assert out["transferred"]["F1"] == pytest.approx(2 / 3)
    b2 = _transfer_frame("2", 0.45, True)
    other = validation_transfer([a, b2], 0.45)
    assert other["folds"]["2"]["threshold"] == 0.9
    with pytest.raises(ConfigError, match="全验证集"):
        validation_transfer([a, b], 0.9)


def test_unavailable_transfer_never_uses_full_threshold():
    a = _transfer_frame("1", 0.9)
    b = _transfer_frame("2", 0.95)
    b["detections"] = []
    result = validation_transfer([a, b], 0.9)
    assert result["folds"]["1"]["threshold"] is None
    assert result["folds"]["1"]["transferred"] is None
    assert result["folds"]["2"]["transferred"]["fn"] == 1
    assert result["transferred"] is None
    assert validation_transfer([a], 0.9)["transferred"] is None
    for rows in ([a, a], [{**a, "image": "test/1/1_1_1.png"}]):
        with pytest.raises(ConfigError, match="验证图片"):
            validation_transfer(rows, 0.9)
    a["ground_truth"][0]["ignored"] = True
    with pytest.raises(ConfigError, match="忽略"):
        validation_transfer([a], 0.9)

"""在临时工作区生成三对归档。无需模型、推理和原始数据。"""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common import paths
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json, write_jsonl, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.eval import board_masks
from pitchside_ads.eval.board_pairs import BoardPairs
from pitchside_ads.eval.football_holdout import BOARD

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def test_pixel_corrections_count_changes_in_both_directions():
    labels = np.array([[1, 1, 1, 2, 3, 0, 0]], dtype=np.uint8)
    baseline = np.array([[1, 1, 0, 1, 0, 1, 0]], dtype=bool)
    candidate = np.array([[1, 0, 1, 0, 1, 1, 1]], dtype=bool)
    pairs = BoardPairs([7, 8, 9])
    rows = pairs.add("one", labels, [baseline] * 3 + [candidate] * 3)
    assert rows[0]["iou"] == 2 / 5 and rows[-1]["iou"] == 2 / 6
    assert rows[-1]["scene"] == "board+net+occlusion"
    data = pairs.report(draws=9)
    group = data["scenes"]["net"]
    assert group == data["scenes"]["all"]
    assert data["scenes"]["no_net"] is None
    assert group["baseline"]["net_fp"]["mean"] == 1
    assert group["candidate"]["occlusion_fp"]["mean"] == 1
    assert group["all_declined_frames"] == 1
    assert {k: v["mean"] for k, v in group["pixel_changes"].items()} == {
        "recovered_fn": 1,
        "introduced_fn": 1,
        "removed_fp": 1,
        "introduced_fp": 2,
    }
    assert data["components"]["large"]["candidate"]["pixel_recall"] is None
    assert data["frames"][0]["target_pixels"] == 3
    assert data["frames"][0]["baseline_iou"] == [2 / 5] * 3
    assert data["frames"][0]["candidate_iou"] == [2 / 6] * 3
    assert data["frames"][0]["mean_iou_delta"] == pytest.approx(2 / 6 - 2 / 5)
    assert data["frames"][0]["pixel_changes"] == {
        k: v["by_seed"] for k, v in group["pixel_changes"].items()
    }
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_paired_bootstrap_shared_seeds_matches_direct_frame_resampling():
    # 交并比不等于逐帧 IoU 的平均数。三对模型的分母也不同。
    pairs = BoardPairs([1, 2, 3])
    sizes = [1, 2, 5, 8, 9]
    counts = []
    for idx, size in enumerate(sizes):
        labels = np.zeros((1, 20), np.uint8)
        labels[0, :size] = 1
        if idx % 2:
            labels[0, -1] = 2
        masks = []
        for j in range(6):
            pred = np.zeros_like(labels, dtype=bool)
            pred[0, : (idx + j + j * j) % (size + 1)] = True
            pred[0, 10 : 10 + (j * idx) % 4] = True
            masks.append(pred)
        rows = pairs.add(str(idx), labels, masks)
        counts.append([(r["intersection"], r["union"]) for r in rows])
    data = pairs.report(seed=71, draws=1375)
    assert data == pairs.report(seed=71, draws=1375)
    assert "跨比赛" in data["resampling"]["scope"]
    for name, ids in {"all": list(range(5)), "net": [1, 3], "no_net": [0, 2, 4]}.items():
        group = data["scenes"][name]
        table = np.asarray(counts)[ids]
        n = len(ids)
        samples = np.random.default_rng(71).multinomial(n, [1 / n] * n, size=1375)
        # 展开实际抽到的帧号，逐次计算六个总交和总并。
        values = []
        for sample in samples:
            repeated = np.repeat(np.arange(n), sample)
            overlap, union = table[repeated].sum(0).T
            score = overlap / union
            values.append((score[3:] - score[:3]).mean())
        expected = np.quantile(values, [0.025, 0.975])
        assert group["global_iou_delta_percentile95"] == pytest.approx(expected)
        iou = table.sum(0)[:, 0] / table.sum(0)[:, 1]
        assert group["global_iou_delta"]["by_seed"] == pytest.approx(iou[3:] - iou[:3])
        assert group["frames"] == n
    assert data["scenes"]["all"]["global_iou_delta"] != data["scenes"]["all"]["frame_iou_delta"]


def test_opposite_seed_gains_cancel_in_every_resample():
    pairs = BoardPairs([1, 2, 3])
    for j in range(9):
        labels = np.ones((1, j + 1), np.uint8)
        a = labels == 1
        b = labels == 0
        baseline = [a, b, b] if j % 2 else [b, a, b]
        pairs.add(str(j), labels, [*baseline, *reversed(baseline[:2]), b])
    result = pairs.report(draws=4096)["scenes"]["all"]
    assert result["global_iou_delta_percentile95"] == [0, 0]
    assert result["improved_frames_by_seed"] == [5, 4, 0]


def test_joint_low_strict_half_threshold_and_oblique_side():
    pairs = BoardPairs([1, 2, 3])
    labels = np.zeros((280, 400), np.uint8)
    labels[:32, :256] = 1  # 8192
    labels[40:72, :256] = 1
    labels[40, 0] = 0  # 8191
    labels[85, 0] = 2
    cv2.fillPoly(
        labels, [np.array([[0, 100], [0, 135], [320, 215], [320, 180]], dtype=np.int32)], 1
    )
    missing = labels == 4
    exact = missing.copy()
    exact[:16, :256] = True
    tiny = missing.copy()
    tiny[100, 0] = True
    pairs.add("valid/000.png", labels, [missing] * 3 + [exact, tiny, missing])
    result = pairs.report(draws=1)
    large = result["components"]["large"]
    assert large["components"] == 2
    assert large["baseline"]["joint_low"] == large["baseline"]["joint_missed"] == 2
    assert large["candidate"]["joint_low"] == 1
    assert large["candidate"]["joint_missed"] == 0
    assert large["candidate"]["missed_by_seed"] == [1, 1, 2]
    assert large["both_groups_low"] == 1
    assert result["components"]["large_net"] == large
    assert result["components"]["large_oblique_side"]["components"] == 1
    flat, slant = result["joint_low_large"]
    assert flat["candidate"] == [0.5, 0, 0]
    assert slant["elongated"] and slant["touches_side"] and slant["angle_degrees"] > 8
    assert large["candidate"]["joint_low_pixels"] == slant["target_pixels"]
    assert large["candidate"]["joint_low_fn"]["by_seed"] == [
        slant["target_pixels"] - k for k in (0, 1, 0)
    ]


def test_width_uses_original_horizontal_box():
    pairs = BoardPairs([31, 32, 33])
    labels = np.zeros((8, 512), np.uint8)
    for i, width in enumerate((127, 128, 511, 512)):
        labels[2 * i, :width] = 1
    pairs.add("frame", labels, [labels == 1] * 6)
    stats = pairs.report(draws=1)["components"]
    assert stats["width_under_128"]["target_pixels"] == 127
    assert stats["width_from_512"]["target_pixels"] == 512


@pytest.mark.parametrize("width", [1600, 1920, 1921])
def test_side_strip_lengths_use_each_original_frame_width(width):
    pairs = BoardPairs([1, 2, 3])
    labels = np.zeros((200, width), np.uint8)
    long_width = (width + 3) // 4
    short_width = long_width - 1
    for x, w in ((0, short_width), (long_width + 5, short_width), (width - long_width, long_width)):
        right = x + w - 1
        points = [[x, 0], [x, 30], [right, 130], [right, 100]]
        cv2.fillPoly(labels, [np.array(points, dtype=np.int32)], 1)
    hit = labels == 1
    left = hit.copy()
    left[:, short_width:] = False
    right = hit.copy()
    right[:, : width - long_width] = False
    pairs.add("first", labels, [left, hit, right, right, left, hit])
    result = pairs.report(draws=1)
    stats = result["components"]
    assert stats["large_oblique"]["components"] == 3
    assert result["joint_low_large"] == []
    details = sorted(result["large_oblique_side_details"], key=lambda row: row["box_xywh"][0])
    assert [r["short"] for r in details] == [True, False]
    assert details[0]["baseline"] == [1, 1, 0]
    assert details[1]["candidate"] == [1, 0, 1]
    short, long = stats["large_oblique_side_short"], stats["large_oblique_side_long"]
    assert short["components"] == long["components"] == 1
    assert short["target_pixels"] == int(left.sum())
    assert long["target_pixels"] == int(right.sum())
    for side in ("baseline", "candidate"):
        for group, row in zip((short, long), details, strict=True):
            assert group[side]["pixel_recall"]["by_seed"] == row[side]
        a, b, total = (
            g[side]["false_negative_pixels"]["by_seed"]
            for g in (short, long, stats["large_oblique_side"])
        )
        assert (np.array(a) + b).tolist() == total


def test_per_frame_net_false_positives_follow_seed_and_exclude_other_labels():
    pairs = BoardPairs([1, 2, 3])
    labels = np.array([[0, 1, 2, 2, 3]], dtype=np.uint8)
    first = np.array([[True, True, True, False, True]])
    full = np.ones(labels.shape, dtype=bool)
    none = labels != 2
    pairs.add("one", labels, [first, full, none, full, none, first])
    pairs.add("two", labels, [none, first, full, none, full, first])
    pairs.add("three", labels * 0 + 1, [full] * 6)
    report = pairs.report(draws=1)
    frames = report["frames"]
    assert frames[0]["baseline_net_fp"] == [1, 2, 0]
    assert frames[0]["candidate_net_fp"] == [2, 0, 1]
    assert report["large_oblique_side_details"] == []
    for side in ("baseline", "candidate"):
        values = [f[f"{side}_net_fp"] for f in frames]
        assert values[-1] == [0, 0, 0]
        for name in ("all", "net"):
            assert (
                np.sum(values, axis=0).tolist() == report["scenes"][name][side]["net_fp"]["by_seed"]
            )


@pytest.mark.parametrize("seeds", [(1, 2), (1, 2, 2), (True, 2, 3), (1, 2, -3), (1.0, 2, 3)])
def test_invalid_seeds(seeds):
    with pytest.raises(ConfigError):
        BoardPairs(seeds)


def test_bad_inputs_and_missing_frames():
    pairs = BoardPairs([1, 2, 3])
    labels = np.ones((2, 3), np.uint8)
    empty = labels * 0
    p = labels == 1
    with pytest.raises(ConfigError):
        pairs.report()
    for source, masks in (
        (empty, [p] * 6),
        (labels + 3, [p] * 6),
        (labels, [p] * 5),
        (labels, [p] * 5 + [labels]),
        (labels, [p] * 5 + [p.T]),
    ):
        with pytest.raises(ConfigError):
            pairs.add("a", source, masks)
    pairs.add("a", labels, [p] * 6)
    with pytest.raises(ConfigError, match="重复"):
        pairs.add("a", labels, [p] * 6)
    for options in ({"draws": True}, {"draws": 0}, {"seed": 2**32}, {"seed": -1}, {"seed": False}):
        with pytest.raises(ConfigError):
            pairs.report(**options)


def _fake_run(stage, index, config, inputs, summary):
    dataset = BOARD.partition("@")[0]
    name = f"20261226-0101{index:02d}-abcd"
    folder = paths.run_dir(stage, name, dataset)
    folder.mkdir(parents=True)
    ref = f"{dataset}/{stage}/{name}"
    write_yaml(folder / "config.yaml", config)
    write_json(
        folder / "run.json",
        {
            "stage": stage,
            "dataset": dataset,
            "ref": ref,
            "run_id": name,
            "inputs": inputs,
            "summary": summary,
            "status": "succeeded",
            "error": None,
            "code": {"git_commit": "a123456"},
        },
    )
    return folder, ref


def _pair_fixture(index, seed):
    inputs = {"dataset": BOARD, "recipe_fp": "recipe", "dataset_fp": "data"}
    folder, model = _fake_run(
        "train", index, {"dataset": BOARD, "framework": {"seed": seed}}, inputs, {}
    )
    config = {
        **inputs,
        "schema": board_masks.SCHEMA,
        "model": model,
        "arch": "synthetic",
        "predictor": "board-union",
        "training_commit": "a123456",
        "weights_sha256": f"weights{index}",
        "raw_fp": "raw",
        "split_fp": "split",
        "imgsz": 960 if index < 3 else 1536,
        "part": "val",
        "params": {"device": "cpu"},
        "thresholds": [0.3],
        "operator": ">=",
        "half": False,
        "retina_masks": False,
    }
    run, ref = _fake_run(board_masks.STAGE, index, config, {}, {"part": "val"})
    row = {
        "image": "valid/000.png",
        "scene": "board+net+occlusion",
        "target_pixels": 2,
        "predicted_pixels": 2,
        "intersection": 1,
        "union": 3,
        "iou": 1 / 3,
    }
    mask = run / "masks" / row["image"]
    mask.parent.mkdir(parents=True)
    pixels = Image.new("L", (4, 2))
    pixels.putdata([255, 0, 255, 0, 0, 0, 0, 0])
    pixels.save(mask)
    write_jsonl(run / "predictions.jsonl", [row])
    score = {"threshold": 0.3, **board_masks._metrics([row])}
    report = {
        **config,
        **score,
        "ref": ref,
        "thresholds_from": ref,
        "task": "segment",
        "geometry": "visible_board_mask_union",
        "simulated": False,
        "selection": "max(global_iou, threshold)",
        "sweep": [score],
        "scenes": board_masks._by_scene([row]),
        "comparable": fingerprint_of(config["imgsz"]),
        "predictions_sha256": hash_file(run / "predictions.jsonl"),
        "masks_fp": fingerprint_folder(run / "masks"),
    }
    write_json(run / "metrics.json", report)
    info = read_json(run / "run.json")
    info["inputs"] = {
        k: report[k]
        for k in (
            "model",
            "dataset",
            "dataset_fp",
            "raw_fp",
            "split_fp",
            "weights_sha256",
            "comparable",
        )
    }
    info["summary"].update(**score, metrics_sha256=hash_file(run / "metrics.json"))
    write_json(run / "run.json", info)
    return ref, run, folder


@pytest.fixture
def archives(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import compare_board_masks as tool

    root = tmp_path / "ws"
    monkeypatch.setenv(paths.ENV_HOME, str(root))
    paths.init_workspace(root)
    labels = paths.raw_source_dir(BOARD.partition("@")[0]) / "labels/valid"
    labels.mkdir(parents=True)
    image = Image.new("P", (4, 2))
    image.putpalette([0, 0, 0, 20, 40, 0, 0, 30, 40, 80, 70, 50])
    image.putdata([1, 1, 2, 3, 0, 0, 0, 0])
    image.save(labels / "000.png")
    monkeypatch.setitem(tool.source.LABEL_FP, "valid", fingerprint_folder(labels))
    items = [_pair_fixture(i, s) for i, s in enumerate((123, 45, 6, 45, 6, 123))]
    yield tool, root, items
    paths.clear_cache()


def test_cli_aligns_real_seeds_and_reads_only_valid(archives):
    tool, root, items = archives
    before = fingerprint_folder(root)
    refs = [r[0] for r in items]
    args = ["--baseline", *refs[:3], "--candidate", *refs[3:], "--draws", "4"]
    result = CliRunner().invoke(tool.main, args)
    assert result.exit_code == 0, result.output
    output = json.loads(result.output)
    assert output["ok"] and output["part"] == "val" and output["seeds"] == [6, 45, 123]
    assert output["scenes"]["all"]["global_iou_delta_percentile95"] == [0, 0]
    assert [r["ref"] for r in output["archives"]["candidate"]] == [refs[4], refs[3], refs[5]]
    assert fingerprint_folder(root) == before
    for extra in (["--part", "test"], ["--seed", "-1"], ["--draws", "0"]):
        assert CliRunner().invoke(tool.main, args + extra).exit_code == 2


def test_cli_bad_archive_reports_one_json_error(archives):
    tool, _, items = archives
    refs = [r[0] for r in items]
    args = ["--baseline", "unrelated", *refs[1:3], "--candidate", *refs[3:]]
    result = CliRunner().invoke(tool.main, args)
    assert result.exit_code == 1 and len(result.output.splitlines()) == 1
    assert not json.loads(result.output)["ok"]


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "missing",
        "different",
        "wrong_type",
        "split",
        "part",
        "training",
        "list",
        "pixels",
        "sweep",
        "summary",
        "masks",
    ],
)
def test_reject_inconsistent_archives(archives, case, monkeypatch):
    tool, _, items = archives
    refs = [r[0] for r in items]
    _, folder, train = items[-1]
    metadata = read_json(folder / "run.json")
    report = read_json(folder / "metrics.json")
    if case == "duplicate":
        refs[-1] = refs[-2]
    elif case == "missing":
        refs.pop()
    elif case in ("different", "wrong_type"):
        write_yaml(
            train / "config.yaml",
            {"dataset": BOARD, "framework": {"seed": 77 if case == "different" else True}},
        )
    elif case == "split":
        report["split_fp"] = metadata["inputs"]["split_fp"] = "different"
        write_yaml(
            folder / "config.yaml",
            {**tool.read_yaml(folder / "config.yaml"), "split_fp": "different"},
        )
    elif case == "part":
        metadata["summary"]["part"] = "test"
        monkeypatch.setattr(tool.source, "_labels", lambda *a: pytest.fail("不应打开标签"))
        monkeypatch.setattr(tool.source, "_read", lambda *a: pytest.fail("不应打开掩膜"))
    elif case == "training":
        t = read_json(train / "run.json")
        t["inputs"]["dataset_fp"] = "changed"
        write_json(train / "run.json", t)
    elif case == "list":
        (folder / "masks/valid/000.png").rename(folder / "masks/valid/001.png")
    elif case == "pixels":
        Image.new("L", (4, 2), 0).save(folder / "masks/valid/000.png")
    elif case == "sweep":
        report["sweep"][0]["intersection"] = 0
    elif case == "summary":
        metadata["summary"]["intersection"] = 999
    elif case == "masks":
        report["masks_fp"] = "wrong"
    if case in ("pixels", "list"):
        report["masks_fp"] = fingerprint_folder(folder / "masks")
    write_json(folder / "metrics.json", report)
    metadata["summary"]["metrics_sha256"] = hash_file(folder / "metrics.json")
    write_json(folder / "run.json", metadata)
    with pytest.raises(ConfigError):
        tool.compare(refs[:3], refs[3:])


def test_change_accounting_matches_per_seed_and_reverses_sign():
    labels = np.array([[1, 1, 1, 2, 3, 0, 0]], dtype=np.uint8)
    low = np.array([[1, 0, 0, 1, 0, 1, 1]], dtype=bool)
    high = np.array([[1, 1, 1, 0, 1, 0, 0]], dtype=bool)
    masks = [low, high, high, high, low, high]
    pairs = BoardPairs([1, 2, 3])
    pairs.add("one", labels, masks)
    report = pairs.report(draws=1)
    parts = report["iou_decomposition"]
    want = {
        "short_tp": 0,
        "long_tp": 0,
        "other_tp": 1 / 6 + 1 / 4,
        "background_fp": 1 / 6,
        "net_fp": 1 / 12,
        "occlusion_fp": -1 / 12,
    }
    assert set(parts) == set(want)
    for key, value in want.items():
        assert parts[key]["by_seed"] == pytest.approx([value, -value, 0])
    assert np.sum([r["by_seed"] for r in parts.values()], axis=0) == pytest.approx(
        report["scenes"]["all"]["global_iou_delta"]["by_seed"]
    )


def test_calibration_separates_reuse_and_reselection():
    from pitchside_ads.eval.board_pairs import threshold_deltas

    def record(a, b):
        return {
            "part": "val",
            "operator": ">=",
            "predictor": "board-union",
            "thresholds": [0.25, 0.50],
            "threshold": 0.25 if a > b else 0.50,
            "sweep": [{"threshold": 0.25, "global_iou": a}, {"threshold": 0.5, "global_iou": b}],
        }

    base = [record(0.8, 0.7), record(0.6, 0.65), record(0.5, 0.5)]
    cand = [record(0.78, 0.85), record(0.69, 0.65), record(0.6, 0.59)]
    d = threshold_deltas(base + cand)
    assert d["reuse_baseline"]["by_seed"] == pytest.approx([-0.02, 0, 0.09])
    assert d["recalibration"]["by_seed"] == pytest.approx([0.07, 0.04, 0.01])
    assert d["same_threshold"][0]["delta"]["by_seed"] == pytest.approx([-0.02, 0.09, 0.1])
    for key, val in (("predictor", "other"), ("thresholds", [0.1, 0.5]), ("operator", ">")):
        assert threshold_deltas([*base, *cand[:2], {**cand[-1], key: val}]) is None
    with pytest.raises(ConfigError):
        threshold_deltas(base + cand[:2])
    with pytest.raises(ConfigError):
        threshold_deltas([*base, *cand[:2], {**cand[-1], "part": "test"}])
    with pytest.raises(ConfigError):
        threshold_deltas([*base, *cand[:2], {**cand[-1], "threshold": 0.7}])


def _factor_inputs():
    pairs = [BoardPairs((1, 2, 3)), BoardPairs((1, 2, 3))]
    frames = []
    for i, count in enumerate((3, 6, 7, 10)):
        labels = np.zeros((1, 16), dtype=np.uint8)
        labels[0, :count] = 1
        labels[0, -1] = 2 if i % 2 else 0
        preds = []
        for j in range(12):
            mask = np.zeros_like(labels, dtype=bool)
            mask[0, : (i * 3 + j * 2 + 2) % (count + 1)] = True
            mask[0, 11 : 11 + (i + j) % 4] = True
            preds.append(mask)
        rows = pairs[0].add(str(i), labels, preds[:6]) + pairs[1].add(str(i), labels, preds[6:])
        frames.append([(r["intersection"], r["union"]) for r in rows])
    reports = []
    for i, (tp, u) in enumerate(np.sum(frames, axis=0)):
        score = float(tp / u)
        threshold = (0.3, 0.6)[i % 2]
        reports.append(
            dict(
                part="val",
                predictor="board-context" if i >= 6 else "board-union",
                operator=">=",
                global_iou=score,
                threshold=threshold,
                thresholds=[0.3, 0.6],
                sweep=[
                    {"threshold": t, "global_iou": score if t == threshold else score / 2}
                    for t in (0.3, 0.6)
                ],
            )
        )
    return *pairs, reports, np.asarray(frames)


def test_factorial_shared_frame_indices_and_common_calibration():
    from pitchside_ads.eval.board_pairs import factorial

    first, second, reports, frames = _factor_inputs()
    result = factorial(first, second, reports, draws=1031, seed=473)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for name, ids in {"all": [0, 1, 2, 3], "net": [1, 3], "no_net": [0, 2]}.items():
        n = len(ids)

        def cross(idx, ids=ids):
            tp, union = frames[ids][idx].sum(0).T
            base, a, b, both = (tp / union).reshape(4, 3)
            return base + both - a - b

        scene = result["scenes"][name]
        weights = np.random.default_rng(473).multinomial(n, [1 / n] * n, size=1031)
        values = [cross(np.repeat(np.arange(n), row)).mean() for row in weights]
        assert scene["interaction_percentile95"] == pytest.approx(
            np.quantile(values, [0.025, 0.975])
        )
        assert scene["interaction"]["by_seed"] == pytest.approx(cross(np.arange(n)))
    calibrated = result["scenes"]["all"]
    fixed = result["reuse_baseline"]
    assert fixed["thresholds"] == [0.3, 0.6, 0.3]
    assert fixed["scores"]["baseline"] == calibrated["scores"]["baseline"]
    assert fixed["scores"]["both"]["mean"] == pytest.approx(
        calibrated["scores"]["both"]["mean"] / 2
    )
    assert calibrated["interaction"]["mean"] == pytest.approx(
        calibrated["b_with_a"]["mean"] - calibrated["b_without_a"]["mean"]
    )


@pytest.mark.parametrize(
    "case",
    ["empty", "seed", "names", "labels", "part", "mixed", "mirror", "grid", "score", "draws"],
)
def test_factorial_rejects_unmatched_inputs(case):
    from pitchside_ads.eval.board_pairs import factorial

    first, second, reports, _ = _factor_inputs()
    if case == "empty":
        reports.pop()
    elif case == "seed":
        second.seeds.reverse()
    elif case == "names":
        first.names[0] = "another"
    elif case == "labels":
        second.tables[0][0, 0, 2] += 5
    elif case == "part":
        reports[-1]["part"] = "test"
    elif case == "mixed":
        reports[-1]["predictor"] = "instance"
    elif case == "mirror":
        reports[-1]["params"] = {"hflip": True}
    elif case == "grid":
        reports[-1]["thresholds"].reverse()
    elif case == "score":
        reports[-1]["global_iou"] += 0.01
    with pytest.raises(ConfigError):
        factorial(first, second, reports, draws=0 if case == "draws" else 5)


def test_factor_cli_validates_all_twelve_archives_and_keeps_pair_mode(archives):
    tool, root, items = archives
    rest = [_pair_fixture(i, s) for i, s in enumerate((45, 123, 6, 6, 45, 123), 6)]
    refs = [r[0] for r in items + rest]
    args = ["--baseline", *refs[:3], "--candidate", *refs[3:6], "--factor-b", *refs[6:9]]
    runner = CliRunner()
    before = fingerprint_folder(root)
    assert runner.invoke(tool.main, args).exit_code == 2
    assert runner.invoke(tool.main, [*args, "--both", *refs[:3]]).exit_code == 1
    out = runner.invoke(tool.main, [*args, "--both", *refs[9:], "--draws", "4"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    assert data["seeds"] == [6, 45, 123]
    assert data["scenes"]["no_net"] is None
    assert data["scenes"]["all"]["interaction_percentile95"] == [0, 0]
    assert data["archives"]["both"][0]["ref"] == refs[9]
    assert before == fingerprint_folder(root)

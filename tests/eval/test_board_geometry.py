"""只在临时目录中手工生成标签与验证归档，无训练、推理和测试凭据。"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import raw_source_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.eval import board_masks
from pitchside_ads.eval.board_geometry import BoardGeometry, RotationStudy, _angle_counts
from pitchside_ads.eval.football_holdout import BOARD

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def _summarize(labels, prediction):
    g = BoardGeometry(predictions=True)
    g.add(labels, prediction)
    return g.report()


def test_near_net_and_isolated_thresholds():
    labels = np.zeros((96, 128), np.uint8)
    labels[20, 20] = 2
    labels[36, 36:38] = 1  # 切比雪夫距离正好为 16 和 17
    labels[20, 21] = 3
    pred = np.zeros_like(labels, bool)
    pred[20, 20:22] = True
    pred[36, 37] = True
    pred[53:69, 32:64] = True  # 正好 512，纵向离真值 17 个像素起
    pred[53:69, 75:107] = True
    pred[53, 75] = False  # 511
    out = _summarize(labels, pred)
    assert out["near_net"]["target_pixels"] == 1
    assert out["near_net"]["false_negative_pixels"] == 1
    assert out["near_net"]["false_positive_pixels"] == 2
    assert out["scenes"]["net"]["intersection"] == 1 and out["scenes"]["no_net"] is None
    assert out["false_positives"] == {
        "background": 1023,
        "net": 1,
        "occlusion": 1,
        "isolated_components": 1,
        "isolated_pixels": 512,
        "isolated_outside_band": 512,
    }


def test_eight_neighbors_and_partial_hit_are_not_isolated():
    labels = np.zeros((64, 64), np.uint8)
    pred = np.zeros_like(labels, bool)
    pred[:16, :16] = True
    pred[16:32, 16:32] = True
    assert _summarize(labels, pred)["false_positives"]["isolated_pixels"] == 512
    labels[0, 0] = 1
    labels[1, 1] = 1
    out = _summarize(labels, pred)
    assert out["components"]["small"]["components"] == 1
    assert out["false_positives"]["isolated_pixels"] == 0
    assert out["components"]["small"]["fn_share"] is None


def test_area_aspect_and_missed_component_boundaries():
    labels = np.zeros((160, 400), np.uint8)
    labels[:32, :64] = 1  # 2048
    labels[40:72, :64] = 1
    labels[40, 0] = 0  # 2047
    labels[80:112, :128] = 1  # 宽恰好为高的四倍
    labels[120:152, :256] = 1  # 面积 8192，宽恰好为高的八倍
    pred = np.zeros_like(labels, bool)
    pred[0, 0] = True
    out = _summarize(labels, pred)["components"]
    assert out["hard"]["components"] == out["hard_no_net"]["components"] == 1
    assert out["hard"]["pixel_recall"] == 1 / 2048
    assert out["hard_net"]["pixel_recall"] is None
    assert out["long"]["components"] == out["large"]["components"] == 1
    assert out["large"]["missed_pixels"] == 8192
    assert out["all"]["missed_components"] == 3


def test_diagonal_uses_principal_axes_not_horizontal_bbox():
    labels = np.zeros((256, 256), np.uint8)
    cv2.fillPoly(labels, [np.array([[20, 4], [4, 20], [200, 216], [216, 200]], np.int32)], 1)
    out = _summarize(labels, labels == 1)
    assert out["components"]["oblique"]["components"] == 1
    assert out["components"]["long"]["components"] == 0
    assert out["components"]["hard"]["components"] == 1
    labels[:] = 0
    labels[:32, :128] = 1  # 主次轴 RMS 之比恰好为 4
    assert _angle_counts(labels, 4096)["under_4"] == 4096
    assert _angle_counts(labels, 4097)["under_4"] == 0
    labels[:, 127] = 0
    assert _angle_counts(labels, 1)["under_4"] == 0


@pytest.mark.parametrize(
    "angle,field", [(0, "under_4"), (9, "from_8"), (11, "from_10_to_13"), (15, "from_13")]
)
def test_angle_bins(angle, field):
    mask = np.zeros((256, 384), np.uint8)
    vertices = cv2.boxPoints(((190, 125), (320, 20), angle))
    cv2.fillPoly(mask, [np.rint(vertices).astype(np.int32)], 1)
    counts = _angle_counts(mask, 512)
    assert counts[field] == mask.sum()
    assert bool(counts["from_10_to_13"]) == (angle == 11)


def test_empty_and_unlabeled_are_distinct():
    empty = np.zeros((16, 16), np.uint8)
    result = _summarize(empty, empty == 1)
    assert result["scenes"]["all"]["global_iou"] is None
    assert result["components"]["all"]["target_share"] is None
    study = RotationStudy(imgsz=32, trials=1)
    study.add(empty)
    assert study.report()["rotations"]["4"]["retention"] is None
    data = BoardGeometry(predictions=False)
    with pytest.raises(ConfigError):
        data.report()
    for labels in (empty.astype(bool), empty + 4, empty[None], empty[:0]):
        with pytest.raises(ConfigError):
            data.add(labels)
    with pytest.raises(ConfigError):
        data.add(empty, empty == 1)
    for pred in (None, empty, empty[:4] == 0):
        with pytest.raises(ConfigError):
            _summarize(empty, pred)


def test_rotation_is_paired_and_deterministic():
    labels = np.zeros((64, 128), np.uint8)
    labels[28:36, 12:116] = 1
    saved = labels.copy()

    def simulate(seed):
        runner = RotationStudy(imgsz=128, trials=8, seed=seed)
        runner.add(labels)
        return runner.report()

    result = simulate(12)
    assert result == simulate(12)
    assert result["rotations"] != simulate(13)["rotations"]
    assert set(result["rotations"]) == {"4", "6", "8"}
    assert all(group["views"] == 8 for group in result["rotations"].values())
    assert result["original"]["under_4"] == 1
    assert np.array_equal(labels, saved)
    for args in ({"trials": -1}, {"trials": True}, {"seed": 2**32}, {"seed": -1}):
        with pytest.raises(ConfigError):
            RotationStudy(imgsz=128, **args)


@pytest.fixture
def archive(workspace, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import analyze_board_geometry as tool

    monkeypatch.setattr(tool, "IMGSZ", 64)
    name = BOARD.partition("@")[0]
    labels = raw_source_dir(name) / "labels"
    for part in ("train", "valid"):
        folder = labels / part
        folder.mkdir(parents=True)
        im = Image.new("P", (4, 2))
        im.putpalette([0, 0, 0, 20, 40, 0, 0, 30, 40, 80, 70, 50])
        im.putdata([1, 1, 2, 3, 0, 0, 0, 0])
        im.save(folder / "000.png")
        monkeypatch.setitem(tool.LABEL_FP, part, fingerprint_folder(folder))
    config = {
        "schema": board_masks.SCHEMA,
        "model": f"{name}/train/20261226-000000-abcd",
        "arch": "fixture",
        "recipe_fp": "recipe",
        "training_commit": "fixture",
        "predictor": "ultralytics",
        "weights_sha256": "fixture",
        "dataset": BOARD,
        "dataset_fp": "dataset",
        "raw_fp": "raw",
        "split_fp": "split",
        "imgsz": 64,
        "part": "val",
        "params": {"imgsz": 64, "device": "cpu"},
        "thresholds": [0.6],
        "operator": ">=",
        "half": False,
        "retina_masks": True,
    }
    row = {
        "image": "valid/000.png",
        "scene": "board+net+occlusion",
        "target_pixels": 2,
        "predicted_pixels": 2,
        "intersection": 1,
        "union": 3,
        "iou": 1 / 3,
    }
    stats = {"threshold": 0.6, **board_masks._metrics([row])}
    with start_run(board_masks.STAGE, dataset=name, config=config) as run:
        mask = run.path("masks", row["image"])
        pixels = Image.new("L", (4, 2))
        pixels.putdata([255, 0, 255, 0, 0, 0, 0, 0])
        pixels.save(mask)
        predictions = run.path("predictions.jsonl")
        write_jsonl(predictions, [row])
        keys = ("schema", "part", "dataset", "split_fp", "params", "thresholds")
        report = {
            **config,
            **stats,
            "ref": run.ref,
            "thresholds_from": run.ref,
            "device": "cpu",
            "task": "segment",
            "geometry": "visible_board_mask_union",
            "simulated": False,
            "selection": "max(global_iou, threshold)",
            "sweep": [stats],
            "scenes": board_masks._by_scene([row]),
            "comparable": fingerprint_of({k: config[k] for k in keys}),
            "masks_fp": fingerprint_folder(run.dir / "masks"),
            "predictions_sha256": hash_file(predictions),
        }
        for k in (
            "model",
            "dataset",
            "dataset_fp",
            "split_fp",
            "raw_fp",
            "weights_sha256",
            "comparable",
        ):
            run.add_input(k, report[k])
        path = run.path("metrics.json")
        write_json(path, report)
        run.summary.update(**stats, part="val", metrics_sha256=hash_file(path))
    return SimpleNamespace(
        ref=run.ref,
        tool=tool,
        folder=run.dir,
        mask=mask,
        labels=labels,
        report=report,
        predictions=predictions,
        row=row,
    )


def test_archive_cli_is_read_only(archive, workspace):
    before = fingerprint_folder(workspace)
    result = CliRunner().invoke(archive.tool.main, [archive.ref, "--trials", "2"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["archive"]["global_iou"] == 1 / 3
    assert report["val"]["scenes"]["all"]["global_iou"] == 1 / 3
    assert report["val"]["false_positives"]["net"] == 1
    assert not report["val"]["angles"]["rotations"]
    assert report["train"]["false_positives"] is None
    assert report["train"]["angles"]["rotations"]["6"]["views"] == 2
    assert fingerprint_folder(workspace) == before


def test_train_only_does_not_open_validation(archive):
    (archive.labels / "valid/000.png").unlink()
    runner = CliRunner()
    result = runner.invoke(archive.tool.main, ["--train-only", "--trials", "0"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "archive" not in data and "val" not in data and not data["train"]["angles"]["rotations"]
    for args in (
        [],
        [archive.ref, "--train-only"],
        [archive.ref, "--trials", "-1"],
        [archive.ref, "--part", "test"],
    ):
        assert runner.invoke(archive.tool.main, args).exit_code == 2


def test_reject_nonvalidation_before_opening_any_labels(archive, monkeypatch):
    path = archive.folder / "run.json"
    info = read_json(path)
    info["summary"]["part"] = "test"
    write_json(path, info)
    monkeypatch.setattr(archive.tool, "_labels", lambda part: pytest.fail("不应读取任何标签"))
    monkeypatch.setattr(archive.tool, "_read", lambda *args: pytest.fail("不应读取任何掩膜"))
    with pytest.raises(ConfigError, match="验证归档"):
        archive.tool.analyze(archive.ref)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "nonbinary",
        "shape",
        "pixels",
        "raw_train",
        "raw_val",
        "summary",
        "row",
        "extra",
        "truncated",
        "recorded_hash",
        "no_hash",
        "partial_hash",
        "simulation",
        "extra_mask_dir",
    ],
)
def test_reject_corruption_even_after_rehash(archive, case):
    report = archive.report
    folder = archive.folder
    if case in ("raw_train", "raw_val"):
        part = "train" if case == "raw_train" else "valid"
        (archive.labels / part / "000.png").write_bytes(b"changed")
    elif case == "missing":
        archive.mask.unlink()
    elif case in ("nonbinary", "shape", "pixels"):
        Image.new(
            "L", (2, 4) if case == "shape" else (4, 2), 1 if case == "nonbinary" else 255
        ).save(archive.mask)
    elif case == "extra":
        Image.new("L", (4, 2)).save(archive.mask.with_name("another.png"))
    elif case == "extra_mask_dir":
        (folder / "masks/other").mkdir()
    elif case == "row":
        write_jsonl(archive.predictions, [{**archive.row, "intersection": True}])
    elif case == "truncated":
        with archive.predictions.open("ab") as stream:
            stream.write(b'{"image":')
    elif case == "simulation":
        report["simulated"] = True
    report["predictions_sha256"] = hash_file(archive.predictions)
    report["masks_fp"] = fingerprint_folder(folder / "masks")
    if case == "recorded_hash":
        report["masks_fp"] = "changed"
    if case in ("no_hash", "partial_hash"):
        report.pop("masks_fp")
    if case == "no_hash":
        report.pop("predictions_sha256")
    path = folder / "metrics.json"
    write_json(path, report)
    info = read_json(folder / "run.json")
    info["summary"]["metrics_sha256"] = hash_file(path)
    if case == "summary":
        info["summary"]["false_positive_pixels"] += 1
    write_json(folder / "run.json", info)
    result = CliRunner().invoke(archive.tool.main, [archive.ref, "--trials", "0"])
    assert result.exit_code == 1 and json.loads(result.output)["ok"] is False


def test_label_roundtrip_counts_only_visible_board_and_handles_ties():
    from pitchside_ads.eval.board_geometry import LabelRoundTrip

    study = LabelRoundTrip((3, 2))
    source = np.array([[1, 2, 3]], dtype=np.uint8)
    original = source.copy()
    study.add(source)
    study.add(np.zeros_like(source))
    summary = study.report()
    assert summary["images"] == 2 and np.array_equal(original, source)
    full = summary["grids"]["3"]
    assert all(r["roundtrip_iou"] == 1 and r["original_pixels"] == 1 for r in full)
    # 3→2 时保留两端，线性还原后中点等于 0.50，只有前两档算入。
    other = summary["grids"]["2"]
    assert [r["threshold"] for r in other] == [0.35, 0.5, 0.65]
    assert [r["added_pixels"] for r in other] == [1, 1, 0]
    assert [r["roundtrip_iou"] for r in other] == [0.5, 0.5, 1]
    assert all(r["removed_pixels"] == 0 for r in other)
    study.add(np.array([[0], [1], [0]], dtype=np.uint8))
    assert study.report()["grids"]["2"][1]["removed_pixels"] == 1


def test_label_roundtrip_empty_and_bad_grids():
    from pitchside_ads.eval.board_geometry import LabelRoundTrip

    for sizes in ((), (2, 2), (-1,), (True,), (2.5,)):
        with pytest.raises(ConfigError):
            LabelRoundTrip(sizes)
    study = LabelRoundTrip((2,))
    with pytest.raises(ConfigError):
        study.report()
    with pytest.raises(ConfigError):
        study.add(np.array([[4]], dtype=np.uint8))
    study.add(np.zeros((2, 2), dtype=np.uint8))
    assert study.report()["grids"]["2"][1]["roundtrip_iou"] is None


def test_label_grid_is_only_in_the_training_diagnostic(archive):
    runner = CliRunner()
    assert runner.invoke(archive.tool.main, [archive.ref, "--grid"]).exit_code == 2
    (archive.labels / "valid/000.png").unlink()
    result = runner.invoke(archive.tool.main, ["--train-only", "--grid", "--trials", "0"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "archive" not in data and "val" not in data
    assert set(data["train"]["label_roundtrip"]["grids"]) == {"960", "1536", "1920"}

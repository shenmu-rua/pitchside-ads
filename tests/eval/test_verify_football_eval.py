"""用两个专项评估的合成夹具生成归档，然后脱离预测器复核。"""

import json
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import (
    read_json,
    read_jsonl,
    read_yaml,
    write_json,
    write_jsonl,
    write_yaml,
)
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks, logo_obb

# 仓库使用 pytest --import-mode=importlib。直接复用两个临时工作区夹具，避免复制数据发布代码。
HERE = Path(__file__).resolve()
audit = run_path(str(HERE.parents[2] / "scripts" / "verify_football_eval.py"))
verify = audit["verify"]
boards = run_path(str(HERE.with_name("test_board_masks.py")))["boards"]
with_cv2 = pytest.mark.skipif(find_spec("cv2") is None, reason="OBB 需要 OpenCV")
if find_spec("cv2") is not None:
    pilot = run_path(str(HERE.with_name("test_logo_obb.py")))["pilot"]


def _save(folder, report):
    """模拟同时修改报告、文件摘要和总分，确保验证器确实重算。"""
    path = folder / "metrics.json"
    write_json(path, report)
    info = read_json(folder / "run.json")
    info["summary"].update({k: report[k] for k in info["summary"] if k in report})
    info["summary"]["metrics_sha256"] = hash_file(path)
    write_json(folder / "run.json", info)


@pytest.fixture
def masks(boards):
    val = board_masks.evaluate_board_masks(
        boards.card.ref, thresholds=[0.2, 0.5, 0.8, 0.9], device="cpu"
    )
    return runs_dir() / val["ref"], val


@pytest.mark.parametrize("case", ["denied", "choice", "part", "release"])
def test_mask_audit_rejects_before_test_samples_or_callbacks(boards, masks, monkeypatch, case):
    _, val = masks
    test = board_masks.evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    folder = runs_dir() / test["ref"]
    info = read_json(folder / "run.json")
    if case == "denied":

        def reject(*args):
            raise ConfigError("凭据缺失")

        monkeypatch.setattr(board_masks.football_holdout, "audit", reject)
    elif case == "choice":
        info["inputs"]["choice_fp"] = "drift"
    elif case == "part":
        info["summary"]["part"] = "val"
    else:
        config = read_yaml(folder / "config.yaml")
        test["dataset"] = config["dataset"] = info["inputs"]["dataset"] = "board-fixture@changed"
        write_yaml(folder / "config.yaml", config)
        write_json(folder / "metrics.json", test)
        info["summary"]["metrics_sha256"] = hash_file(folder / "metrics.json")
    write_json(folder / "run.json", info)
    requested, callbacks = [], []
    gate = verify.__globals__["check_gate"]

    def trace(*args, **kwargs):
        requested.append(kwargs["part"])
        return gate(*args, **kwargs)

    monkeypatch.setitem(verify.__globals__, "check_gate", trace)
    with pytest.raises(ConfigError):
        verify(
            test["ref"],
            mask_part=info["summary"]["part"],
            on_mask=lambda *args: callbacks.append(args[0]["image"]),
        )
    assert (requested, callbacks) == ([], [])


def test_mask_archive_and_calibration_are_read_only(boards, masks):
    folder, val = masks
    test = board_masks.evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    before = fingerprint_folder(runs_dir())
    replay = verify(test["ref"])
    assert replay["threshold"] == 0.8 and replay["thresholds_from"] == val["ref"]
    assert replay["global_iou"] == 1 / 4 and replay["empty_fp_rate"] == 1
    assert len(boards.calls) == 4 and before == fingerprint_folder(runs_dir())
    # 即使测试集自身完好，验证记录丢失也不能通过。
    (folder / "masks/valid/001.png").unlink()
    with pytest.raises(ConfigError, match=r"掩膜文件|masks_fp"):
        verify(test["ref"])


@pytest.mark.parametrize(
    "case",
    [
        "mask",
        "nonbinary",
        "summary",
        "scene",
        "sweep",
        "different_best",
        "rows",
        "configuration",
        "lineage",
        "train_path",
        "partial_line",
        "partial_digest",
        "weights",
    ],
)
def test_tampering_is_rejected(boards, masks, case):
    folder, val = masks
    if case in {"mask", "nonbinary"}:
        path = folder / "masks/valid/000.png"
        Image.new("L", (4, 2), 1 if case == "nonbinary" else 0).save(path)
        val["masks_fp"] = fingerprint_folder(folder / "masks")
        val["predictions_sha256"] = hash_file(folder / "predictions.jsonl")
    elif case in {"summary", "lineage"}:
        path = folder / "run.json"
        info = read_json(path)
        if case == "summary":
            info["summary"]["union"] += 1
        else:
            info["inputs"]["split_fp"] = "replaced"
        write_json(path, info)
    elif case == "configuration":
        path = folder / "config.yaml"
        config = read_yaml(path)
        config["params"]["max_det"] += 1
        write_yaml(path, config)
    elif case == "weights":
        (boards.root / "best.pt").write_bytes(b"replacement")
    elif case == "train_path":
        path = boards.root / "run.json"
        train = read_json(path)
        train["summary"]["weights"] = "other.pt"
        write_json(path, train)
    elif case == "partial_line":
        path = folder / "predictions.jsonl"
        with path.open("ab") as stream:
            stream.write(b'{"image":')
        val.update(
            predictions_sha256=hash_file(path), masks_fp=fingerprint_folder(folder / "masks")
        )
    elif case == "scene":
        val["scenes"]["board+net+occlusion"]["worst_image"] = "wrong.png"
    elif case == "sweep":
        val["sweep"][0]["global_iou"] = 0.1
    elif case == "different_best":
        # 0.5 和 0.8 的二值结果相同。仅平手取高的规则可发现漂移。
        val["threshold"] = 0.5
    elif case == "partial_digest":
        val.pop("masks_fp", None)
        val["predictions_sha256"] = hash_file(folder / "predictions.jsonl")
    else:
        path = folder / "predictions.jsonl"
        rows = read_jsonl(path)
        write_jsonl(path, rows[::-1])
        val.update(
            predictions_sha256=hash_file(path), masks_fp=fingerprint_folder(folder / "masks")
        )
    if case not in {"summary", "lineage"}:
        _save(folder, val)
    with pytest.raises(PitchsideError):
        verify(val["ref"])


def test_external_and_recorded_mask_digests(boards, masks):
    _, val = masks
    test = board_masks.evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    folder = runs_dir() / test["ref"]
    path = folder / "masks/test/000.png"
    old_fp = fingerprint_folder(folder / "masks")
    prediction_sha = hash_file(folder / "predictions.jsonl")
    test.pop("masks_fp", None)
    test.pop("predictions_sha256", None)
    _save(folder, test)
    replay = verify(test["ref"], masks_fp=old_fp, predictions_sha256=prediction_sha)
    assert replay["archived_hashes"] is False
    with pytest.raises(ConfigError, match="predictions_sha256"):
        verify(test["ref"], predictions_sha256="wrong")
    # 交换两个真值为 1 的位置，总面积及交并比不变，仅逐文件指纹可检测。
    image = Image.new("L", (4, 2))
    image.putdata([0, 255, 0, 0, 255, 0, 0, 0])
    image.save(path)
    assert verify(test["ref"])["global_iou"] == 1 / 4
    with pytest.raises(ConfigError, match="外部 masks_fp"):
        verify(test["ref"], masks_fp=old_fp)
    test.update(masks_fp=old_fp, predictions_sha256=prediction_sha)
    _save(folder, test)
    with pytest.raises(ConfigError, match="masks_fp"):
        verify(test["ref"])
    test.update(masks_fp=fingerprint_folder(folder / "masks"))
    _save(folder, test)
    assert verify(test["ref"])["archived_hashes"] is True


def test_test_threshold_and_params_are_frozen(boards, masks):
    _, val = masks
    test = board_masks.evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    folder = runs_dir() / test["ref"]
    test.update(threshold=0.5, thresholds=[0.5])
    _save(folder, test)
    with pytest.raises(ConfigError, match="测试阈值"):
        verify(test["ref"])
    test.update(threshold=0.8, thresholds=[0.8])
    test["params"]["device"] = "0"
    _save(folder, test)
    config = read_yaml(folder / "config.yaml")
    config["params"]["device"] = "0"
    write_yaml(folder / "config.yaml", config)
    with pytest.raises(ConfigError, match=r"config\.yaml"):
        verify(test["ref"])


def test_cli_errors_and_success(masks):
    folder, val = masks
    runner = CliRunner()
    check = runner.invoke(audit["main"], [val["ref"]])
    assert check.exit_code == 0 and json.loads(check.output)["global_iou"] == 1
    (folder / "predictions.jsonl").unlink()
    for ref in (
        val["ref"],
        "bad",
        "x/train/20261226-000000-abcd",
        "../mask-eval/20261226-000000-abcd",
    ):
        result = runner.invoke(audit["main"], [ref])
        assert result.exit_code == 1 and json.loads(result.output)["ok"] is False


@with_cv2
def test_obb_recompute_ap_and_test_replay(pilot):
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    test = logo_obb.evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    before = fingerprint_folder(runs_dir())
    assert verify(val["ref"])["threshold"] == 0.8
    result = verify(test["ref"])
    assert result["AP50-95"] == result["AP50"] == 0.5 and result["F1"] == 0
    assert len(pilot.calls) == 4 and before == fingerprint_folder(runs_dir())
    (runs_dir() / val["ref"] / "predictions.jsonl").write_bytes(b"")
    with pytest.raises(ConfigError, match="predictions_sha256"):
        verify(test["ref"])


@with_cv2
@pytest.mark.parametrize(
    "case", ["quad", "truth", "tp", "by_game", "f1", "threshold", "ap", "lost"]
)
def test_obb_rejects_rehashed_corruption(pilot, case):
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    folder = runs_dir() / val["ref"]
    path = folder / "predictions.jsonl"
    rows = read_jsonl(path)
    if case == "quad":
        rows[0]["detections"][0]["quad"] = rows[0]["detections"][1]["quad"]
    elif case == "truth":
        rows[0]["ground_truth"][0]["quad"] = rows[0]["detections"][1]["quad"]
    elif case == "tp":
        rows[0]["tp"] = 0
    elif case == "by_game":
        val["by_game"]["2"]["tp"] = 0
    elif case == "lost":
        rows.pop()
    elif case == "threshold":
        val["threshold"] = 0.7
    elif case == "ap":
        val["AP50-95"] = 0.1
    else:
        val["F1"] = 0.8
    write_jsonl(path, rows)
    val["predictions_sha256"] = hash_file(path)
    _save(folder, val)
    with pytest.raises(ConfigError):
        verify(val["ref"])


@pytest.mark.parametrize("flip", [None, True])
def test_dense_archive_pixel_sweep_without_instances(boards, monkeypatch, flip):
    from types import SimpleNamespace

    import numpy as np

    from pitchside_ads.models.card import write_card

    boards.card.predictor = "board-union"
    write_card(boards.root, boards.card)
    calls = []

    def predict(image):
        calls.append(image.name)
        p = np.zeros((2, 4), np.float32)
        if image.name == "000.png":
            p[0] = [0.7, 0.8, 0.4, 0]
        return p

    def load(entry, **params):
        assert params == {"imgsz": 320, "device": "cpu", **({"hflip": True} if flip else {})}
        return SimpleNamespace(predict_probabilities=predict, mask_device="cpu")

    monkeypatch.setattr(board_masks, "load_predictor", load)
    evaluate = board_masks.evaluate_board_masks
    for unsupported in (dict(nms_iou=0.7), dict(max_det=30)):
        with pytest.raises(ConfigError, match="NMS"):
            evaluate(boards.card.ref, thresholds=[0.5], **unsupported)
    val = evaluate(boards.card.ref, thresholds=[0.4, 0.6, 0.7, 0.8], device="cpu", hflip=flip)
    assert val["retina_masks"] is False
    assert [r["global_iou"] for r in val["sweep"]] == [2 / 3, 1, 1, 0.5]
    assert verify(val["ref"])["threshold"] == 0.7
    test = evaluate(boards.card.ref, part="test", calibration=val["ref"])
    assert "sweep" not in test and test["thresholds"] == [0.7]
    assert verify(test["ref"])["global_iou"] == 1
    assert test["params"] == val["params"] and test["params"].get("hflip") is flip
    with pytest.raises(ConfigError, match="镜像"):
        evaluate(boards.card.ref, part="test", calibration=val["ref"], hflip=not flip)
    assert calls == ["000.png", "001.png"] * 2


@pytest.mark.parametrize(
    "case",
    ["all_pixels", "empty_capacity", "missed_size", "bool_mean", "no_hit", "impossible_mean"],
)
def test_sweep_rejects_impossible_nonwinning_counts(masks, case):
    """两张 4×2 图，正帧有 2 个前景像素。篡改未入选项并同步所有派生指标与摘要。"""
    folder, val = masks
    low, _, _, high = val["sweep"]
    if case in ("all_pixels", "empty_capacity"):
        # 报错的空帧数为 0 时，正帧最多容纳 6 个 FP。即使空帧也误报，最多也只有 14 个。
        fp = 15 if case == "all_pixels" else 7
        low.update(
            false_positive_pixels=fp,
            union=2 + fp,
            global_iou=2 / (2 + fp),
            pixel_precision=2 / (2 + fp),
            mean_positive_iou=2 / (2 + fp),
        )
        if case == "all_pixels":
            low.update(empty_false_positives=1, empty_fp_rate=1.0)
    elif case == "missed_size":
        high.update(
            intersection=1,
            false_negative_pixels=1,
            global_iou=0.5,
            pixel_precision=1.0,
            pixel_recall=0.5,
        )
    elif case == "bool_mean":
        low["mean_positive_iou"] = True
    elif case == "no_hit":
        low["mean_positive_iou"] = 0.0
    else:
        # 同样的 TP 和 FP，预测掩膜又有包含关系，逐帧 IoU 不能变化。
        val["sweep"][1]["mean_positive_iou"] = 0.9
    _save(folder, val)
    with pytest.raises(ConfigError, match="候选统计"):
        verify(val["ref"])


@with_cv2
def test_logo_observer_rejects_test_before_reading_predictions_and_rehashed_drift(pilot):
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    held = logo_obb.evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    seen = []

    def observe(rows, sizes, report):
        seen.append((len(rows), sizes, report["threshold"]))

    verify(val["ref"], on_logo_val=observe)
    assert seen == [(2, {"val/2/2_000001_01.png": (6, 6), "val/2/2_000001_02.png": (6, 6)}, 0.8)]
    (runs_dir() / held["ref"] / "predictions.jsonl").unlink()
    with pytest.raises(ConfigError, match="验证运行"):
        verify(held["ref"], on_logo_val=observe)
    folder = runs_dir() / val["ref"]
    val["threshold"] = 0.3
    _save(folder, val)
    with pytest.raises(ConfigError):
        verify(val["ref"], on_logo_val=observe)
    assert len(seen) == 1

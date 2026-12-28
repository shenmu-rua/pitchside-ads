"""用手工布尔图及合成归档验证误差分解。无模型推理依赖。"""

import json
import sys
from pathlib import Path
from runpy import run_path

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks
from pitchside_ads.eval.board_errors import BoardErrors, error_counts

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
HERE = Path(__file__).resolve()
boards = run_path(str(HERE.with_name("test_board_masks.py")))["boards"]


@pytest.fixture
def cli(monkeypatch):
    scripts = HERE.parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "analyze_board_errors.py"))["main"]


@pytest.fixture
def val(boards):
    return board_masks.evaluate_board_masks(
        boards.card.ref, thresholds=[0.2, 0.5, 0.8, 0.9], device="cpu"
    )


def _invoke(cli, *args, success=True):
    result = CliRunner().invoke(cli, list(args))
    assert result.exit_code == (0 if success else 1), (result.output, result.exception)
    data = json.loads(result.output)
    assert data["ok"] is success
    if not success:
        assert "frames" not in data
    return data


def test_disjoint_categories_and_inclusive_cutoffs():
    y = np.zeros((240, 320), dtype=bool)
    p = np.zeros_like(y)
    y[10:26, 10:42] = True  # 刚好 512，整块都在边界带内，先划入整段漏检
    p[10:26, 45:77] = True  # 刚好 512，与上方真值相邻，仍归孤立大块
    y[90:160, 100:190] = True
    p[90:160, 100:190] = True
    p[110, [109, 110]] = False  # 内侧距离 10、11
    p[110, [90, 89]] = True  # 外侧距离 10、11
    p[84, 92] = True  # 距角点 10
    p[83, 92] = True  # 距角点大于 10
    r = error_counts(y, p)
    assert (r["missed_components"], r["missed_pixels"]) == (1, 512)
    assert (r["isolated_components"], r["isolated_pixels"]) == (1, 512)
    assert (r["boundary_fn"], r["boundary_fp"], r["other_pixels"]) == (1, 2, 3)
    assert (
        r["error_pixels"]
        == 1030
        == sum(
            r[k] for k in ("missed_pixels", "isolated_pixels", "boundary_pixels", "other_pixels")
        )
    )


def test_diagonal_attachment_does_not_count_as_isolated():
    y = np.zeros((110, 150), dtype=bool)
    p = np.zeros_like(y)
    y[10:40, 10:40] = True
    p[39, 39] = True
    p[40:90, 40:140] = True
    r = error_counts(y, p)
    assert r["isolated_pixels"] == r["missed_pixels"] == 0
    assert r["error_pixels"] == 5899
    assert r["boundary_pixels"] + r["other_pixels"] == r["error_pixels"]


def test_empty_perfect_and_no_off_image_background():
    a = np.zeros((12, 16), dtype=bool)
    assert not any(error_counts(a, a).values())
    assert not any(error_counts(~a, ~a).values())
    for y, p in ((a, ~a), (~a, a)):
        r = error_counts(y, p)
        assert r["other_pixels"] == a.size and r["boundary_pixels"] == 0


def test_bad_inputs_and_missing_dependency(monkeypatch):
    y = np.zeros((12, 16), dtype=bool)
    for a, b in ((y, y.T), (y[:0], y[:0]), (y, y.astype(np.uint8)), (y[0], y[0])):
        with pytest.raises(ConfigError, match="布尔"):
            error_counts(a, b)
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ConfigError, match="OpenCV"):
        error_counts(y, y)


def test_bad_callback_data_is_rejected():
    y = np.zeros((12, 16), dtype=bool)
    study = BoardErrors()
    with pytest.raises(ConfigError, match="非空"):
        study.report({"ok": True})
    row = {"image": "valid/000.png", "target_pixels": 1, "intersection": 0, "predicted_pixels": 0}
    with pytest.raises(ConfigError, match="逐帧"):
        study.add(row, y, y)
    study.add(dict(row, target_pixels=0, union=0, scene="empty", iou=None), y, y)
    with pytest.raises(ConfigError, match="images"):
        study.report({"ok": True, "images": 2})


def test_verified_val_is_read_only_and_does_not_rerun_prediction(cli, boards, val):
    before = fingerprint_folder(runs_dir())
    data = _invoke(cli, val["ref"])
    assert data["total"]["images"] == 2 and data["total"]["error_pixels"] == 0
    assert data["archive"]["threshold"] == 0.8
    assert data["archive"]["masks_fp"] == val["masks_fp"]
    assert set(data["hash_sources"].values()) == {"archived"}
    assert set(data["by_scene"]) == {"board+net+occlusion", "empty"}
    assert [f["image"] for f in data["frames"]] == ["valid/000.png", "valid/001.png"]
    assert len(boards.calls) == 2 and fingerprint_folder(runs_dir()) == before


def test_explicit_archived_test_only_and_no_calibration_frames(cli, boards, val):
    frozen = board_masks.evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    assert "分区" in _invoke(cli, frozen["ref"], success=False)["error"]
    assert "分区" in _invoke(cli, val["ref"], "--part", "test", success=False)["error"]
    data = _invoke(cli, frozen["ref"], "--part", "test")
    assert data["archive"]["thresholds_from"] == val["ref"]
    assert data["total"]["images"] == 2 and data["total"]["error_pixels"] == 3
    assert [f["image"] for f in data["frames"]] == ["test/000.png", "test/001.png"]
    assert data["total"]["boundary_pixels"] == 2
    assert data["total"]["other_pixels"] == 1
    assert len(boards.calls) == 4


def test_tamper_and_late_digest_failure_emit_no_result(cli, val):
    _invoke(cli, "bad", success=False)
    _invoke(cli, val["ref"], "--masks-fp", "wrong", success=False)
    _invoke(cli, val["ref"], "--predictions-sha256", "wrong", success=False)
    (runs_dir() / val["ref"] / "masks/valid/000.png").write_bytes(b"modified")
    assert "masks_fp" in _invoke(cli, val["ref"], success=False)["error"]


def test_legacy_hash_provenance(cli, val):
    folder = runs_dir() / val["ref"]
    fp, sha = val.pop("masks_fp"), val.pop("predictions_sha256")
    write_json(folder / "metrics.json", val)
    run = read_json(folder / "run.json")
    run["summary"]["metrics_sha256"] = hash_file(folder / "metrics.json")
    write_json(folder / "run.json", run)
    legacy = _invoke(cli, val["ref"])
    assert set(legacy["hash_sources"].values()) == {"computed_only"}
    pinned = _invoke(cli, val["ref"], "--masks-fp", fp, "--predictions-sha256", sha)
    assert set(pinned["hash_sources"].values()) == {"external"}

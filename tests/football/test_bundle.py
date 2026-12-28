"""校准模型打包、独立回读、来源核对和异常恢复。只用临时合成数据。"""

from pathlib import Path
from runpy import run_path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks
from pitchside_ads.football import bundle

boards = run_path(str(Path(__file__).resolve().parents[1] / "eval/test_board_masks.py"))["boards"]


@pytest.fixture
def source(boards, tmp_path):
    record = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.5, 0.8], device="cpu")
    selected = {
        "model": boards.card.ref,
        "threshold": record["threshold"],
        "calibration": record["ref"],
        "dataset_fp": record["dataset_fp"],
        "split_fp": record["split_fp"],
        "weights_sha256": record["weights_sha256"],
        "metrics_sha256": hash_file(runs_dir() / record["ref"] / "metrics.json"),
    }
    proof = tmp_path / "selection.json"
    write_json(
        proof,
        {"schema": "football-validation-choice-v1", "selected": selected, "checkpoints_read": True},
    )
    return record, tmp_path / "delivery", proof


def test_portable_bundle_unchanged_weights_and_no_alias(boards, source, monkeypatch):
    record, dest, proof = source
    before = fingerprint_folder(runs_dir())
    manifest = bundle.pack(boards.card.ref, record["ref"], dest, choice=proof)
    assert manifest == read_json(dest / "manifest.json")
    assert set(p.name for p in dest.iterdir()) == {
        "best.pt",
        "model.json",
        "calibration.json",
        "manifest.json",
    }
    assert before == fingerprint_folder(runs_dir())
    assert boards.card.thresholds == {"board": 0.12}
    monkeypatch.setattr(bundle, "runs_dir", lambda: pytest.fail("回读无需原工作区"))
    entry, val = bundle.open_bundle(dest, choice=proof)
    assert entry.card.thresholds == {"board": 0.8} and entry.card.aliases == []
    assert entry.card.thresholds_from == record["ref"] and record["ref"] == val["ref"]
    assert entry.weights.read_bytes() == b"fixture"
    assert not entry.weights.samefile(boards.root / "best.pt")


@pytest.mark.parametrize("name", ["best.pt", "model.json", "calibration.json", "manifest.json"])
def test_corrupt_or_missing_file_blocks_load(source, name):
    val, dest, _ = source
    bundle.pack(val["model"], val["ref"], dest)
    path = dest / name
    path.write_bytes(b"{}")
    with pytest.raises(ConfigError, match="校验"):
        bundle.open_bundle(dest)
    path.unlink()
    with pytest.raises(ConfigError, match="缺少"):
        bundle.open_bundle(dest)


def test_relative_weight_escape_rejected_even_with_new_manifest(source):
    val, dest, _ = source
    bundle.pack(val["model"], val["ref"], dest)
    card = read_json(dest / "model.json")
    card["weights"]["best"] = "../other.pt"
    write_json(dest / "model.json", card)
    write_json(dest / "manifest.json", bundle._manifest(dest))
    with pytest.raises(ConfigError, match="模型卡"):
        bundle.open_bundle(dest)


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "calibration",
        "weights_sha256",
        "metrics_sha256",
        "threshold",
        "dataset_fp",
        "split_fp",
    ],
)
def test_mismatched_selection_is_not_published(source, field):
    record, dest, proof = source
    doc = read_json(proof)
    doc["selected"][field] = "wrong"
    write_json(proof, doc)
    with pytest.raises(ConfigError, match="选模记录"):
        bundle.pack(record["model"], record["ref"], dest, choice=proof)
    assert not dest.exists()


def test_keep_existing_directory_and_remove_partial_output(tmp_path):
    target = tmp_path / "new"
    with pytest.raises(RuntimeError), bundle.new_output(target) as stage:
        (stage / "first").write_bytes(b"incomplete")
        raise RuntimeError
    assert not target.exists()
    target.mkdir()
    (target / "prior").write_bytes(b"123")
    with pytest.raises(ConfigError, match="已经存在"), bundle.new_output(target):
        pytest.fail("不得覆盖")
    assert (target / "prior").read_bytes() == b"123"


def test_relative_bundle_uses_the_verified_absolute_path(source, tmp_path, monkeypatch):
    record, _, proof = source
    monkeypatch.chdir(tmp_path)
    package = Path(" 模型 A")
    other = Path("模型 A")
    other.mkdir()
    (other / "best.pt").write_bytes(b"another model")
    bundle.pack(record["model"], record["ref"], package, choice=proof)

    entry, _ = bundle.open_bundle(package, choice=proof)
    expected = (package / "best.pt").resolve()
    assert Path(str(entry.weights).strip()) == expected
    monkeypatch.chdir(other)
    assert entry.weights.read_bytes() == b"fixture"

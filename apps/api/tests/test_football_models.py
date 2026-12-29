"""Queue integration with isolated validation runs and synthetic 4×2/6×6 fixtures."""

import json
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.football import bundle, inference
from pitchside_ads.football import model_sources as fm
from pitchside_ads.models import dino_features
from pitchside_api.football_models import FootballModels

_FIXTURES = Path(__file__).resolve().parents[3] / "tests/eval"
boards = run_path(str(_FIXTURES / "test_board_masks.py"))["boards"]
if find_spec("cv2") is not None:
    pilot = run_path(str(_FIXTURES / "test_logo_obb.py"))["pilot"]


@pytest.fixture(autouse=True)
def no_external_config(monkeypatch):
    monkeypatch.delenv("PITCHSIDE_FOOTBALL_MODEL_CONFIG", raising=False)


@pytest.fixture
def calibrated(boards):
    return board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.5, 0.8], device="cpu")


@pytest.fixture
def logo_record(pilot):
    return logo_obb.evaluate_logo_obb(pilot.card.ref, part="val", device="cpu")


def _config(tmp_path, *, bundles=None, galleries=None):
    file = tmp_path / "trusted.json"
    write_json(
        file,
        {
            "schema": "football-model-sources-v1",
            "bundles": bundles or {},
            "galleries": galleries or {},
        },
    )
    return file


def _package(tmp_path, calibrated):
    path = tmp_path / "saved"
    bundle.pack(calibrated["model"], calibrated["ref"], path)
    return path, {"path": path.name, "manifest_sha256": hash_file(path / bundle.MANIFEST)}


def test_vote_pins_primary_and_auxiliary_sources(tmp_path, monkeypatch):
    """真实选模元数据，两个辅助预测器使用合成掩膜。"""
    np = pytest.importorskip("numpy")
    table = read_json(_FIXTURES.parents[1] / "docs/soccernet-choice.json")
    choice = tmp_path / "private-table.json"
    write_json(choice, table)
    winner = table["selected"]
    rows = [row for row in table["rows"] if row["group"] == winner["group"]]
    service = FootballModels()
    loaded = []
    verified = []
    by_id = {row["calibration"]: row for row in rows}
    # 同时覆盖隔离目录中的显式模型包和本机验证记录。
    auxiliary = [r for r in rows if r != winner]
    name = f"board-seed-{auxiliary[0]['seed']}"
    service._bundles[name] = {}
    by_id["bundle:" + name] = auxiliary[0]

    def snapshot(*, board, device):
        row = by_id[board]
        data = dict(
            row,
            id=board,
            part="val",
            simulated=False,
            task="segment",
            calibration_sha256=row["metrics_sha256"],
            thresholds_from=row["calibration"],
            dataset=table["dataset"],
        )
        return dict(board=data, device=device, logo=None, brand={"enabled": False})

    def load(pin):
        identifier = pin["board"]["id"]
        loaded.append(identifier)
        assert pin["logo"] is None and pin["brand"]["enabled"] is False
        mask = np.zeros((4, 6), bool)
        mask[:, 1:3] = True
        return SimpleNamespace(
            board=SimpleNamespace(predict=lambda frame, size: mask),
            verify=lambda: verified.append(identifier),
        )

    monkeypatch.setattr(service, "snapshot", snapshot)
    monkeypatch.setattr(service, "load", load)
    original = snapshot(board=winner["calibration"], device="cpu")
    primary = dict(original, logo={"id": "logo"}, brand={"enabled": True, "references": 2})
    with pytest.raises(ConfigError):
        service.vote_snapshot(original, str(choice))
    with pytest.raises(ConfigError):
        service.vote_snapshot(
            dict(primary, board=snapshot(board=auxiliary[0]["calibration"], device="cpu")["board"]),
            str(choice),
        )
    pin = service.vote_snapshot(primary, str(choice))
    assert loaded == [] and pin["choice_sha256"] == hash_file(choice)
    assert pin["members"][0]["board"] == primary["board"]
    with pytest.raises(ConfigError):
        service.load_vote_review(primary, str(choice), dict(pin, choice_sha256="0" * 64))
    runner = service.load_vote_review(primary, str(choice), pin)
    assert sorted(loaded) == sorted(["bundle:" + name, auxiliary[1]["calibration"]])
    evidence = runner.evidence()
    assert "private" not in json.dumps(evidence)
    assert set(evidence["members"][0]) == {"seed", "weights_sha256", "calibration_sha256"}
    evidence["members"].clear()
    assert len(runner.evidence()["members"]) == 3
    image = Image.new("RGB", (6, 4))
    raw = np.zeros((4, 6), bool)
    raw[:, 0] = True
    assert runner.predict(image, raw, lambda n, total: n >= 8).sum() == 12
    assert not runner.predict(image, raw, lambda n, total: n >= 9).any()
    assert raw.sum() == 4
    runner.verify()
    assert verified == loaded
    choice.write_bytes(choice.read_bytes() + b" ")
    with pytest.raises(ConfigError):
        runner.verify()
    with pytest.raises(ConfigError):
        service.load_vote_review(primary, str(choice), pin)


def test_board_only_replays_exact_validation_without_aliases_or_brand(
    calibrated, boards, monkeypatch
):
    service = FootballModels()
    before = fingerprint_folder(runs_dir())
    monkeypatch.setattr(fm, "_load_brand", lambda *_: pytest.fail("must not load DINO"))
    candidate = service.catalog()["board"][0]
    assert candidate["id"] == calibrated["ref"] and candidate["verification"] == "metadata"
    snap = service.snapshot(board=candidate["id"])
    assert snap["device"] == "cpu" and snap["board"]["params"]["device"] == "cpu"
    assert snap["board"]["threshold"] == 0.8 and boards.card.thresholds == {"board": 0.12}
    assert snap["logo"] is None and snap["brand"] == {
        "enabled": False,
        "id": None,
        "status": "not_configured",
    }
    assert str(runs_dir()) not in json.dumps(snap)
    loaded = service.load(snap)
    assert loaded.logo is None and loaded.brand is None and loaded.board.threshold == 0.8
    target, _ = inference.validation_source(boards.card.ref, calibrated["ref"])
    assert target.part == "val"
    mask = loaded.board.predict(target.images / target.samples[0].id, (4, 2))
    assert mask.shape == (2, 4) and int(mask.sum()) == 2
    loaded.verify()
    assert all(sid.startswith("valid/") for sid, _ in boards.calls)
    assert fingerprint_folder(runs_dir()) == before


@pytest.mark.skipif(find_spec("cv2") is None, reason="四角点夹具依赖 OpenCV")
def test_optional_logo_uses_its_own_fixed_calibration(calibrated, logo_record, monkeypatch):
    service = FootballModels()
    assert service.catalog()["logo"][0]["id"] == logo_record["ref"]
    snap = service.snapshot(board=calibrated["ref"], logo=logo_record["ref"])
    assert snap["logo"]["calibration"] == logo_record["ref"]
    assert snap["logo"]["geometry"] == logo_obb.GEOMETRY

    def backend(entry, **kwargs):
        assert kwargs["device"] == "cpu"
        if entry.card.task == "segment":
            return SimpleNamespace(mask_device="cpu", predict_masks=lambda _: [])
        return SimpleNamespace(
            obb_device="cpu",
            predict_quads=lambda _: [
                ("logo", 0.8, (0, 1, 1, 0, 5, 4, 4, 5)),
                ("logo", 0.3, (0, 1, 1, 0, 5, 4, 4, 5)),
            ],
        )

    monkeypatch.setattr(inference, "load_predictor", backend)
    loaded = service.load(snap)
    assert loaded.brand is None and loaded.logo.threshold == 0.8
    result = loaded.logo.predict(Image.new("RGB", (6, 6)), (6, 6))
    assert [row["score"] for row in result] == [0.8]
    loaded.verify()
    with pytest.raises(ConfigError):
        service.snapshot(board=logo_record["ref"])
    with pytest.raises(ConfigError):
        service.snapshot(board=calibrated["ref"], logo=calibrated["ref"])


def test_offline_pinned_bundle_needs_no_training_workspace(tmp_path, calibrated, monkeypatch):
    path, source = _package(tmp_path, calibrated)
    config = _config(tmp_path, bundles={"main": source})
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_MODEL_CONFIG", str(config))
    monkeypatch.setenv("PITCHSIDE_HOME", str(tmp_path / "absent"))
    monkeypatch.setattr(inference, "validation_source", lambda *_: pytest.fail("offline"))
    service = FootballModels()
    assert [i["id"] for i in service.catalog()["board"]] == ["bundle:main"]
    snap = service.snapshot(board="bundle:main")
    assert snap["board"]["manifest_sha256"] == hash_file(path / bundle.MANIFEST)
    loaded = service.load(snap)
    loaded.verify()
    assert loaded.board.threshold == calibrated["threshold"]
    (path / bundle.WEIGHTS).write_bytes(b"changed")
    with pytest.raises(ConfigError):
        loaded.verify()
    with pytest.raises(ConfigError):
        service.load(snap)


def test_requires_fixed_refs_and_strict_device(calibrated, tmp_path):
    service = FootballModels()
    for identifier in (
        "prod",
        "board",
        calibrated["model"],
        calibrated["ref"][:-1],
        str(tmp_path),
        "../mask-eval/20261226-000000-aaaa",
        "bundle:missing",
        "https://example.invalid",
    ):
        with pytest.raises(ConfigError):
            service.snapshot(board=identifier)
    for device in (0, None, True, "cuda", "0,1", "auto", " 0", "-1", "cuda:0"):
        with pytest.raises(ConfigError):
            service.snapshot(board=calibrated["ref"], device=device)
    with pytest.raises(ConfigError):
        service.snapshot(board=calibrated["ref"], brand="gallery:any")


def test_nonvalidation_and_simulated_inputs_are_rejected_even_with_updated_hash(calibrated, boards):
    service = FootballModels()
    folder = runs_dir() / calibrated["ref"]
    path = folder / "metrics.json"
    run = read_json(folder / "run.json")
    for field, value in (
        ("simulated", True),
        ("part", "test"),
        ("part", "train"),
        ("selection", "frozen"),
        ("operator", ">"),
        ("thresholds_from", "prod"),
        ("threshold", True),
        ("geometry", "other"),
        ("threshold", 0.5),
        ("dataset_fp", "other"),
        ("model", "alias"),
    ):
        write_json(path, {**calibrated, field: value})
        run["summary"].update(
            metrics_sha256=hash_file(path),
            threshold=calibrated["threshold"] if field != "threshold" else value,
        )
        write_json(folder / "run.json", run)
        assert not service.catalog()["board"]
        with pytest.raises(ConfigError):
            service.snapshot(board=calibrated["ref"])
    write_json(path, calibrated)
    run["summary"].update(metrics_sha256=hash_file(path), threshold=calibrated["threshold"])
    write_json(folder / "run.json", run)
    assert service.catalog()["board"]
    for field, value in (
        ("simulated", True),
        ("predictor", "demo"),
        ("task", "obb"),
        ("classes", ["other"]),
        ("weights", {"best": "../other.pt"}),
    ):
        write_json(boards.root / "model.json", {**boards.card.to_dict(), field: value})
        with pytest.raises(ConfigError):
            service.snapshot(board=calibrated["ref"])


def test_catalog_is_metadata_only_and_does_not_open_test_metrics(calibrated, monkeypatch):

    service = FootballModels()
    folder = runs_dir() / calibrated["ref"]
    orig = read_json(folder / "run.json")
    for index in range(65):
        run_id = f"20260101-000000-{index:04x}"
        target = folder.parent / run_id
        ref = target.relative_to(runs_dir()).as_posix()
        record = {**calibrated, "ref": ref, "thresholds_from": ref}
        write_json(target / "metrics.json", record)
        summary = {**orig["summary"], "metrics_sha256": hash_file(target / "metrics.json")}
        if index == 0:
            summary["part"] = "test"
        write_json(target / "run.json", {**orig, "run_id": run_id, "ref": ref, "summary": summary})
    original = fm._read

    def guarded(path):
        assert path.suffix == ".json"
        if path.parent.name == "20260101-000000-0000":
            assert path.name == "run.json"
        return original(path)

    def forbidden(*args, **kwargs):
        pytest.fail("catalog may not read weights, build a predictor, or verify the whole dataset")

    monkeypatch.setattr(fm, "_read", guarded)
    monkeypatch.setattr(fm, "hash_file", forbidden)
    monkeypatch.setattr(fm, "_load_brand", forbidden)
    monkeypatch.setattr(inference, "validation_source", forbidden)
    monkeypatch.setattr(inference, "_settings", forbidden)
    monkeypatch.setattr(inference, "load_predictor", forbidden)
    records = service.catalog()["board"]
    assert len(records) == 65 and all(i["verification"] == "metadata" for i in records)
    assert [item["id"] for item in records] == sorted(item["id"] for item in records)
    assert all("metrics" not in item for item in records)


def test_source_changes_and_stale_queued_inputs_fail_before_loading(
    calibrated, boards, monkeypatch
):
    service = FootballModels()
    folder = runs_dir() / calibrated["ref"]
    snap = service.snapshot(board=calibrated["ref"])
    loaded = service.load(snap)
    monkeypatch.setattr(inference, "load_predictor", lambda *_a, **_k: pytest.fail("stale input"))
    for field, value in (
        ("threshold", 0.5),
        ("weights_sha256", "a" * 64),
        ("classes", ["logo"]),
        ("model", "production"),
        ("unknown", "unused"),
        ("simulated", 0),
    ):
        forged = deepcopy(snap)
        forged["board"][field] = value
        with pytest.raises(ConfigError):
            service.load(forged)
    for filename in (
        folder / "predictions.jsonl",
        folder / "metrics.json",
        folder / "run.json",
        boards.root / "best.pt",
        boards.root / "run.json",
        boards.root / "model.json",
        next((folder / "masks").rglob("*.png")),
    ):
        original = filename.read_bytes()
        filename.write_bytes(original + b" ")
        with pytest.raises(ConfigError):
            loaded.verify()
        with pytest.raises(ConfigError):
            service.load(snap)
        filename.write_bytes(original)
    loaded.verify()
    loaded.board.threshold = 0.1
    with pytest.raises(ConfigError):
        loaded.verify()


def test_pinned_manifest_prevents_repacked_bundle_and_undocumented_choices(tmp_path, calibrated):
    path, source = _package(tmp_path, calibrated)
    service = FootballModels(_config(tmp_path, bundles={"main": source}))
    assert service.snapshot(board="bundle:main")
    (path / "best.pt").write_bytes(b"new")
    write_json(path / bundle.MANIFEST, bundle._manifest(path))
    assert not [m for m in service.catalog()["board"] if m["id"] == "bundle:main"]
    with pytest.raises(ConfigError):
        service.snapshot(board="bundle:main")
    for value in (
        {"path": str(path)},
        {**source, "choice": "choice.json"},
        {**source, "path": "../outside"},
        {**source, "path": "//server/internal"},
    ):
        service = FootballModels(_config(tmp_path, bundles={"main": value}))
        with pytest.raises(ConfigError):
            service.snapshot(board="bundle:main")


def test_invalid_or_duplicate_config_is_rejected(tmp_path):
    path = tmp_path / "trusted.json"
    for text in (
        '{"schema":"football-model-sources-v1","extra":1}',
        '{"schema":"football-model-sources-v1","bundles":{"prod":{},"prod":{}}}',
        '{"schema":"football-model-sources-v1","bundles":{"../x":{}}}',
        '{"schema":"other"}',
        "not-json",
    ):
        path.write_text(text, encoding="utf8")
        with pytest.raises(ConfigError):
            FootballModels(path)


@pytest.mark.skipif(find_spec("cv2") is None, reason="四角点夹具依赖 OpenCV")
def test_gallery_and_encoder_are_explicit_and_pinned(
    calibrated, logo_record, tmp_path, monkeypatch
):
    img = tmp_path / "brand.png"
    Image.new("RGB", (3, 2), (1, 2, 3)).save(img)
    gallery = tmp_path / "gallery.json"
    write_json(
        gallery,
        {
            "schema": "football-brand-gallery-v1",
            "references": [
                {
                    "image": img.name,
                    "sha256": hash_file(img),
                    "brand_id": "sponsor",
                    "split": "reference",
                    "source": "original",
                    "origin": "custom-art",
                }
            ],
        },
    )
    weights = tmp_path / "encoder.bin"
    weights.write_bytes(b"synthetic-only")
    monkeypatch.setattr(dino_features, "SHA256", hash_file(weights))
    monkeypatch.setattr(dino_features, "N_BYTES", weights.stat().st_size)
    source = {
        "gallery": gallery.name,
        "gallery_sha256": hash_file(gallery),
        "weights": weights.name,
        "threshold": 0.77,
        "margin": 0.22,
    }
    config = _config(tmp_path, galleries={"main": source})
    service = FootballModels(config)
    calls = []

    def encoder(kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            evidence=lambda: {
                **snap["brand"],
                "gallery_pinned": True,
                "model_sha256": dino_features.SHA256,
            }
        )

    monkeypatch.setattr(fm, "_load_brand", encoder)
    assert service.catalog()["brand"][0]["id"] == "gallery:main"
    args = {"board": calibrated["ref"], "logo": logo_record["ref"]}
    no_brand = service.snapshot(**args)
    assert no_brand["brand"]["status"] == "not_selected" and not calls
    assert service.load(no_brand).brand is None and not calls
    snap = service.snapshot(**args, brand="gallery:main")
    assert not calls and snap["brand"]["gallery_sha256"] == hash_file(gallery)
    assert img.name not in json.dumps(snap) and weights.name not in json.dumps(snap)
    loaded = service.load(snap)
    assert loaded.brand is not None and len(calls) == 1
    assert calls[0]["device"] == "cpu" and calls[0]["threshold"] == 0.77
    loaded.verify()
    for path in (img, weights, gallery):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ConfigError):
            loaded.verify()
        path.write_bytes(original)
    assert len(calls) == 1
    policy = dict(min_score=0.7, min_margin=0.1, chroma_floor=0.1)
    configured = {**source, "suggestion": policy}
    guarded = FootballModels(_config(tmp_path, galleries={"main": configured}))
    with pytest.raises(ConfigError):
        guarded.snapshot(**args, brand="gallery:main")
    configured.update(threshold=None, margin=None)
    guarded = FootballModels(_config(tmp_path, galleries={"main": configured}))
    snap = guarded.snapshot(**args, brand="gallery:main")
    assert snap["brand"]["suggestion"] == policy
    guarded.load(snap).verify()
    assert calls[-1]["suggestion"] == policy
    bad = {**source, "excluded_sha256": [hash_file(img)]}
    service = FootballModels(_config(tmp_path, galleries={"main": bad}))
    with pytest.raises(ConfigError):
        service.snapshot(**args, brand="gallery:main")

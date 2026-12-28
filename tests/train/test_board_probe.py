"""端到端使用隔离发布、合成语义权重和内存追踪替身。没有 PyTorch 时仍检查注册与预检。"""

import importlib
import shutil
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_yaml, write_json, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import area_dir, dataset_config_path, pretrained_dir, raw_source_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.fingerprints import processed_fingerprint, raw_fingerprint
from pitchside_ads.data.core.model import Sample, Split
from pitchside_ads.data.core.version import write_version
from pitchside_ads.eval import board_masks
from pitchside_ads.models import board_probe as probe
from pitchside_ads.models import dino_features as dino
from pitchside_ads.models.card import read_card
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.predictor import load_predictor
from pitchside_ads.train import service
from pitchside_ads.train.metrics import read_metrics
from pitchside_ads.train.recipe import DatasetRef, Recipe, load_recipe
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.tracking import _flatten
from pitchside_ads.train.trainers import board_probe as training

ROOT = Path(__file__).resolve().parents[2]


def test_recipe_and_registry_keep_existing_trainers_independent():
    recipe = load_recipe("football-board-sn-probe")
    assert recipe.mlflow and recipe.experiment == "football-board-sn"
    assert str(recipe.dataset) == "football-board-sn@f0ada83eb26d"
    entry = TRAINERS.entry(recipe.trainer)
    assert recipe.trainer == "board-probe"
    assert entry.meta["predictor"] == "board-probe" and entry.meta["evidence"] == "board_probe"
    assert entry.meta["temporary_train_val"] is True and "ultralytics" not in entry.meta["requires"]
    assert entry.meta["pretrained_file"] == dino.FILENAME
    trainer = entry.obj(**recipe.trainer_params)
    assert trainer.defaults() == recipe.framework
    assert not trainer.check_framework(recipe.framework)
    files = trainer.input_files()
    assert files["pretrained"].name == "dinov2-small.bin"
    assert all(path.is_file() for name, path in files.items() if name != "pretrained")
    assert not any(p.suffix == ".pt" for p in files.values())
    for model in ("yolo11s-seg.pt", "../dinov2-small.bin", "https://invalid", ""):
        with pytest.raises(ConfigError):
            entry.obj(model=model)


@pytest.mark.parametrize(
    "bad",
    [
        {"encoder_lr": 0.001},
        {"edge_gain": 0.0},
        {"radius_px": 4},
        {"phase": True},
        {"fusion": True},
        {"workers": 1},
        {"device": "cpu"},
        {"imgsz": 32},
        {"device": "0,1"},
        {"seed": -1},
        {"epochs": 2},
        {"grad_clip": False},
        {"positive_weight": 0},
        {"weight_decay": float("nan")},
        {"deterministic": False},
    ],
)
def test_bad_framework_rejected_before_training(bad):
    trainer = TRAINERS.get("board-probe")()
    assert trainer.check_framework({**trainer.defaults(), **bad})


def test_preflight_checks_input_before_touching_framework(workspace, tmp_path, monkeypatch):
    trainer = TRAINERS.get("board-probe")()
    job = SimpleNamespace(
        task="detect",
        classes=("wrong",),
        data_yaml=tmp_path / "missing",
        framework=trainer.defaults(),
    )
    monkeypatch.setattr(training, "_device", pytest.fail)
    assert len(trainer.preflight(job)) == 3
    job.task, job.classes = "segment", ("board",)
    job.data_yaml.touch()
    assert "缺少" in trainer.preflight(job)[0]
    trainer.input_files()["pretrained"].write_bytes(b"dummy")
    assert "SHA-256" in trainer.preflight(job)[0]


@pytest.fixture
def tiny(workspace, monkeypatch):
    """保留所有 768 个特征通道和真实线性头，只缩小冻结读取器以控制落盘体积。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    class Reader(torch.nn.Module):
        def __init__(self, state, stride):
            super().__init__()
            assert stride == 16
            self.conv = torch.nn.Conv2d(3, 384, 1)
            self.load_state_dict(state, strict=True)
            self.requires_grad_(False).eval()

        def train(self, mode=True):
            return super().train(False)

        @torch.no_grad()
        def forward(self, x):
            f = self.conv(torch.nn.functional.avg_pool2d(x, 16))
            return f, f * 2

    generator = torch.Generator().manual_seed(12)
    weights = {
        "conv.weight": torch.rand(384, 3, 1, 1, generator=generator) - 0.5,
        "conv.bias": torch.rand(384, generator=generator) - 0.5,
    }
    source = pretrained_dir() / dino.FILENAME
    torch.save(weights, source)
    monkeypatch.setattr(dino, "N_BYTES", source.stat().st_size)
    monkeypatch.setattr(dino, "SHA256", hash_file(source))
    monkeypatch.setattr(dino, "PARAMETERS", sum(p.numel() for p in weights.values()))
    monkeypatch.setattr(dino, "frozen_reader", Reader)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return source


def _version():
    """原图索引真值、独立训练轮廓及受保护测试分区。"""
    name = "probe-fixture"
    settings = {
        "classes": ["board"],
        "task": "segment",
        "source": {"format": "soccernet_board"},
        "split": {"method": "preset"},
    }
    write_yaml(
        dataset_config_path(name),
        {
            **settings,
            "name": name,
            "source": {**settings["source"], "dir": "synthetic-probe"},
        },
    )
    assignment = {
        "train/0.png": "train",
        "train/1.png": "train",
        "train/2.png": "train",
        "valid/0.png": "val",
        "valid/1.png": "val",
        "test/0.png": "test",
    }
    raw = raw_source_dir("synthetic-probe")
    samples = []
    for sid in assignment:
        empty = sid.endswith("1.png")
        samples.append(Sample(sid, 64, 32, "no_objects" if empty else "labeled"))
        mask = Image.new("P", (64, 32))
        mask.putpalette([0, 0, 0, 255, 0, 0])
        if not empty:
            mask.paste(1, (0, 8, 49, 17))
        path = raw / "labels" / sid
        path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(path)

    fps = {"raw": raw_fingerprint(raw)}

    def export(folder):
        for sid, part in assignment.items():
            path = folder / part / "images" / sid
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (64, 32), (20, 80, 30))
            row = ""
            if not sid.endswith("1.png"):
                image.paste((255, 120, 110), (0, 8, 49, 17))
                row = "0 0 0.25 0.75 0.25 0.75 0.5 0 0.5\n"
            image.save(path)
            label = (folder / part / "labels" / sid).with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(row, encoding="utf-8")
        write_yaml(folder / "data.yaml", {"names": ["board"]})
        quality = folder.parent / "quality.json"
        write_json(quality, {})
        fps["quality"] = hash_file(quality)

    version, _ = write_version(
        name,
        processed_fingerprint(fps["raw"], settings, 3),
        samples=samples,
        split=Split("preset", {}, assignment),
        info={
            "pipeline_version": 3,
            "created_by": "synthetic/data/20260101-000000-aaaa",
            "settings": settings,
            "fingerprints": fps,
            "export": {"data_yaml": "export/data.yaml"},
        },
        build_export=export,
    )
    return version


class TrackingStub:
    """只在本测试的临时夹具里模拟平台追踪回读。"""

    uri = None

    def __init__(self, enabled, experiment):
        assert enabled
        self.experiment = experiment
        self.history = {}
        self.run_id = "synthetic-fixture"
        self.artifacts = area_dir("mlflow") / "artifacts" / self.run_id / "artifacts"

    def start(self, run, config):
        self.local = run
        self.config = config
        run.set_mlflow_run(self.run_id)

    def log_epoch(self, row):
        for k, v in row.items():
            if k != "epoch":
                self.history.setdefault(k, []).append(SimpleNamespace(step=row["epoch"], value=v))

    def finish(self, ok, artifacts):
        self.local.summary["tracking"] = "finished" if ok else "failed"
        if ok:
            self.artifacts.mkdir(parents=True)
            for item in artifacts:
                shutil.copy2(item, self.artifacts)

    def get_run(self, key):
        assert key == self.run_id
        record = self.local.info
        metadata = {
            "ref": record["ref"],
            "command": record["command"],
            **record["inputs"],
            **record["code"],
        }
        return SimpleNamespace(
            info=SimpleNamespace(
                run_id=key,
                status="FINISHED",
                experiment_id="fixture",
                artifact_uri=self.artifacts.as_uri(),
            ),
            data=SimpleNamespace(
                tags={"pitchside." + k: str(v) for k, v in metadata.items()},
                params={k: str(v) for k, v in _flatten(self.config).items()},
            ),
        )

    def get_experiment(self, key):
        return SimpleNamespace(name=self.experiment)

    def list_artifacts(self, key):
        return [SimpleNamespace(path=file.name, is_dir=False) for file in self.artifacts.iterdir()]

    def get_metric_history(self, key, metric):
        assert key == self.run_id
        return self.history[metric]


@pytest.fixture
def trained(tiny, monkeypatch, request):
    torch = pytest.importorskip("torch")
    version = _version()
    tracker = TrackingStub(True, version.dataset)
    monkeypatch.setattr(service, "Tracker", lambda *_: tracker)
    verifier = importlib.import_module("verify_training")
    monkeypatch.setattr(verifier, "_client", lambda: tracker)
    recipe = Recipe(
        name="fixture",
        dataset=DatasetRef(version.dataset, version.version),
        trainer="board-probe",
        trainer_params=getattr(request, "param", {"model": dino.FILENAME}),
        framework={
            "device": "cpu",
            "amp": "fp32",
            "warmup_epochs": 1,
            "epochs": 2,
            "imgsz": 64,
            "batch": 2,
        },
    )
    before = fingerprint_folder(version.path)
    plan = service.plan_training(recipe)
    parts = []
    original = training.load_frames

    def frames(job, part, imgsz):
        assert job.data_yaml != plan.job.data_yaml and not (job.data_yaml.parent / "test").exists()
        parts.append(part)
        return original(job, part, imgsz)

    monkeypatch.setattr(training, "load_frames", frames)
    state = torch.random.get_rng_state()
    with start_run("train", dataset=version.dataset, config=plan.config) as run:
        result = service.run_training(plan, run=run)
    assert torch.equal(state, torch.random.get_rng_state())
    assert parts == ["train", "val"] and not list(run.dir.glob("trainval-*"))
    assert fingerprint_folder(version.path) == before and hash_file(tiny) == dino.SHA256
    return SimpleNamespace(
        tracker=tracker,
        plan=plan,
        folder=run.dir,
        ref=run.ref,
        result=result,
        verifier=verifier,
        card=read_card(run.dir),
        source=tiny,
        version=version,
    )


@pytest.mark.parametrize("trained", [{}, {"model": dino.FILENAME}], indirect=True)
def test_service_card_trusted_replay_and_model_only_validation(trained, monkeypatch):
    result, card = trained.result, trained.card
    assert card.arch == result.arch == probe.ARCH
    assert card.predictor == "board-probe" and card.task == "segment" and card.classes == ["board"]
    assert card.imgsz == 64 and card.metrics == result.metrics
    doc = read_json(trained.folder / "framework/union.json")
    assert doc["updates"] == 4 and doc["shape"] == [32, 64]
    assert doc["probe"]["trainable"] == probe.TRAINABLE
    assert doc["probe"]["frozen"] == dino.PARAMETERS
    assert doc["probe"]["semantic_shape"] == [28, 56]
    assert doc["peak_allocated_bytes"] is None and "ultralytics" not in doc
    rows = read_metrics(trained.folder / "metrics.csv")
    assert len(rows) == 2 and all(row["encoder_lr"] is None for row in rows)
    assert all(row["mAP50"] is None and row["mask_mAP50"] is None for row in rows)
    raw = trained.verifier.verify(trained.ref)
    assert raw["checkpoint"] is None and raw["epochs"] == 2
    checked = trained.verifier.verify(trained.ref, trusted_checkpoint=True)
    assert checked["checkpoint"]["epoch"] == doc["best"]["epoch"]
    assert checked["weights_sha256"] == hash_file(result.weights)
    assert checked["union"] == doc and checked["pretrained_sha256"] == dino.SHA256
    monkeypatch.setattr(dino, "read_pretrained", pytest.fail)
    predict = load_predictor(ModelEntry(card, trained.folder), device="cpu")
    image = Image.new("RGB", (47, 29), (100, 45, 8))
    output = predict.predict_probabilities(image)
    assert output.shape == (29, 47) and 0 <= output.min() <= output.max() <= 1
    assert len(predict.predict([image])) == 1
    val = board_masks.evaluate_board_masks(card.ref, device="cpu", thresholds=[0.05, 0.5, 0.95])
    evaluation = importlib.import_module("verify_football_eval")
    verified = evaluation.verify(val["ref"], mask_part="val")
    assert verified["images"] == 2 and verified["thresholds_from"] == val["ref"]
    assert verified["archived_hashes"] and verified["global_iou"] == val["global_iou"]
    assert val["params"] == {"imgsz": 64, "device": "cpu"}
    from pitchside_ads.football.bench import benchmark_football

    measured = benchmark_football(card.ref, val["ref"], warmup=1, passes=1)
    summary = importlib.import_module("verify_football_bench").verify(measured["ref"])
    assert summary["ok"] and summary["mismatches"] == 0 and summary["images"] == 2


def test_replay_frozen_tensors_determinism_and_changed_input(trained, tmp_path):
    torch = pytest.importorskip("torch")
    original, plan = service.plan_rerun(trained.ref)
    assert original == trained.ref and plan.config == trained.plan.config
    out = tmp_path / "replay"
    out.mkdir()
    with (
        start_run("train", dataset=plan.version.dataset, config=plan.config) as run,
        service._training_copy(plan, run) as path,
    ):
        rows = []
        result = plan.trainer.train(replace(plan.job, data_yaml=path), out, rows.append)
    saved, again = [
        torch.load(r.weights, weights_only=True, map_location="cpu")
        for r in (trained.result, result)
    ]
    assert result.metrics == trained.result.metrics and saved["epoch"] == again["epoch"]
    assert all(torch.equal(v, again["model"][k]) for k, v in saved["model"].items())
    for k, v in dino.read_pretrained(trained.source).items():
        assert torch.equal(v, saved["model"]["reader." + k])
    info = read_json(trained.folder / "run.json")
    info["inputs"]["probe_model_sha256"] = "0" * 64
    write_json(trained.folder / "run.json", info)
    with pytest.raises(service.PreflightError) as failure:
        service.plan_rerun(trained.ref)
    assert failure.value.problems == ["训练输入 probe_model_sha256 已改变，无法复现该次训练"]


def test_checkpoint_rejects_incompatible_or_corrupt_state(trained, tmp_path):
    torch = pytest.importorskip("torch")
    state = torch.load(trained.result.weights, weights_only=True, map_location="cpu")
    target = tmp_path / "wrong.pt"
    for field, value in (
        ("arch", "other"),
        ("task", "obb"),
        ("classes", ["logo"]),
        ("args.imgsz", True),
        ("args.model", "yolo11s-seg.pt"),
        ("args.semantic_sha256", "wrong"),
        ("args.stride", 8),
        ("args.layers", [1, 12]),
        ("args.optimizer", "SGD"),
        ("args.layers", torch.tensor([6, 12])),
        ("epoch", True),
        ("model.head.weight", torch.zeros(256, 1, 1, 1)),
        ("model.head.bias", torch.zeros(256).half()),
        ("model.head.bias", torch.full((256,), float("inf"))),
        ("model.reader.conv.weight", torch.full((384, 3, 1, 1), float("nan"))),
    ):
        bad = deepcopy(state)
        first, dot, key = field.partition(".")
        if dot:
            bad[first][key] = value
        else:
            bad[first] = value
        torch.save(bad, target)
        with pytest.raises(ConfigError):
            probe.load(target, "cpu", expected_arch=probe.ARCH)


def test_tampered_probe_evidence_rejected_even_without_checkpoint(trained, monkeypatch):
    monkeypatch.setattr(probe, "load", pytest.fail)
    monkeypatch.setattr(probe, "load_checkpoint", pytest.fail)
    doc_path = trained.folder / "framework" / "union.json"
    doc = read_json(doc_path)
    for field, value in (
        ("updates", 5),
        ("device", "cuda:0"),
        ("shape", [64, 64]),
        ("train", 4),
        ("probe.trainable", 0),
        ("probe.frozen", 0),
        ("probe.semantic_shape", [14, 28]),
        ("best.epoch", False),
        ("peak_allocated_bytes", 1000),
    ):
        bad = deepcopy(doc)
        first, dot, key = field.partition(".")
        if dot:
            bad[first][key] = value
        else:
            bad[first] = value
        write_json(doc_path, bad)
        with pytest.raises((ValueError, ConfigError)):
            trained.verifier.verify(trained.ref)
    write_json(doc_path, doc)
    args_path = trained.folder / "framework" / "args.yaml"
    args = read_yaml(args_path)
    args["stride"] = 8
    write_yaml(args_path, args)
    with pytest.raises((ValueError, ConfigError)):
        trained.verifier.verify(trained.ref)


def test_synthetic_smoke_exercises_real_head_and_independent_reload(tiny):
    smoke = importlib.import_module("smoke_board_probe")
    for device in ("", "cpu:0", "0,1", "cuda:0", "-1"):
        with pytest.raises(ConfigError):
            smoke.exercise(device, 42)
    result = smoke.exercise("cpu", 42)
    assert result["synthetic"] and result["device"] == "cpu"
    assert result["updates"] == 2 and result["shape"] == [64, 96]
    assert result["probability_max_abs"] == 0 and result["head_changed"]
    assert result["frozen_unchanged"] and hash_file(tiny) == dino.SHA256


def test_trusted_verifier_matches_frozen_parameters_even_after_local_digest_update(trained):
    torch = pytest.importorskip("torch")
    path = trained.result.weights
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["model"]["reader.conv.bias"][0] += 1
    torch.save(checkpoint, path)
    summary = trained.folder / "framework/union.json"
    doc = read_json(summary)
    doc["weights_sha256"] = hash_file(path)
    write_json(summary, doc)
    args = read_yaml(trained.folder / "framework/args.yaml")
    inputs = read_json(trained.folder / "run.json")["inputs"]
    entry = ModelEntry(trained.card, trained.folder)
    with pytest.raises(ValueError, match="冻结张量"):
        trained.verifier._probe_evidence(
            entry,
            trained.plan.config,
            args,
            inputs,
            {"train": 3, "val": 2},
            trained.tracker,
            True,
        )


def test_probe_interruption_releases_train_val_copy_and_restores_cpu_context(tiny, monkeypatch):
    torch = pytest.importorskip("torch")
    version = _version()
    recipe = Recipe(
        name="fixture",
        dataset=DatasetRef(version.dataset, version.version),
        trainer="board-probe",
        trainer_params={"model": dino.FILENAME},
        mlflow=False,
        framework={"device": "cpu", "amp": "fp32", "warmup_epochs": 0, "epochs": 1, "imgsz": 64},
    )
    before = fingerprint_folder(version.path)
    plan = service.plan_training(recipe)
    state = torch.random.get_rng_state()
    enabled = torch.are_deterministic_algorithms_enabled()

    def stop(*args, **kwargs):
        raise KeyboardInterrupt("合成中断")

    monkeypatch.setattr(training, "_validate", stop)
    with (
        pytest.raises(KeyboardInterrupt, match="合成中断"),
        start_run("train", dataset=version.dataset, config=plan.config) as run,
    ):
        service.run_training(plan, run=run)
    assert read_json(run.dir / "run.json")["status"] == "interrupted"
    assert not (run.dir / "model.json").exists() and not list(run.dir.glob("trainval-*"))
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.are_deterministic_algorithms_enabled() == enabled
    assert fingerprint_folder(version.path) == before
    original, rerun = service.plan_rerun(run.ref)
    assert original == run.ref and rerun.config == plan.config

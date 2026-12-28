"""局部曝光只影响训练 RGB。合成测试不启动训练或读取数据集。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import append_csv_row, read_yaml, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.board_union import ARCH
from pitchside_ads.train.board_data import _resize
from pitchside_ads.train.board_exposure import LocalExposure, local_exposure
from pitchside_ads.train.metrics import append_epoch
from pitchside_ads.train.overrides import merge
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers.board_union import _batches, _training_frames
from pitchside_ads.train.trainers.board_union_refine import BoardRefinementTrainer

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
AUDIT = run_path(str(ROOT / "scripts" / "verify_training.py"))
PARENT = "football-board-sn/train/20261226-090000-abcd"
DIGEST = "e" * 64


def _config(enabled):
    recipe = read_yaml(ROOT / "configs/train/football-board-sn-refine.yaml")
    sets = [
        f"trainer.params.parent={PARENT}",
        f"trainer.params.parent_sha256={DIGEST}",
        "framework.imgsz=1536",
    ]
    if enabled:
        sets.append("trainer.params.local_exposure=true")
    config, _ = merge({}, recipe, sets)
    params = TRAINERS.check_params("board-refine", config["trainer"]["params"], where="test")
    trainer = TRAINERS.get("board-refine")(**params)
    assert not trainer.check_framework(config["framework"])
    return trainer, config, trainer.arguments(SimpleNamespace(framework=config["framework"]))


def test_activation_is_one_extra_parameter(workspace):
    base, config, before = _config(False)
    candidate, changed, after = _config(True)
    assert base.defaults() == candidate.defaults() and "local_exposure" not in before
    assert changed["trainer"]["params"].pop("local_exposure") is True and config == changed
    assert after == {**before, "local_exposure": True}
    paths = candidate.input_files()
    assert paths.pop("local_exposure").name == "board_exposure.py"
    assert paths == base.input_files()
    assert not base.local_exposure


@pytest.mark.parametrize("value", [1, 0, None, "false", "true", []])
def test_strict_switch(value):
    with pytest.raises(ConfigError, match="local_exposure"):
        BoardRefinementTrainer(parent=PARENT, parent_sha256=DIGEST, local_exposure=value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("phase", True),
        ("degrees", 6.0),
        ("imgsz", 960),
        ("edge_gain", 0.5),
        ("fragment_gain", 1),
        ("background_gain", 1),
    ],
)
def test_forbidden_combination(key, value):
    trainer, config, _ = _config(True)
    assert trainer.check_framework({**config["framework"], key: value})


@pytest.mark.parametrize(
    ("shape", "size", "bounds"),
    [
        ((108, 192), 960, (0, 2, 960, 542)),
        ((108, 192), 1536, (0, 0, 1536, 864)),
        ((192, 108), 960, (2, 0, 542, 960)),
        ((100, 100), 65, (15, 15, 80, 80)),
    ],
)
def test_only_content_pixels_change(shape, size, bounds):
    boxes = []
    image, mask = _resize(
        np.full((*shape, 3), 114, np.uint8), np.ones(shape, np.uint8), size, content_boxes=boxes
    )
    assert boxes == [bounds]
    valid = mask.astype(bool)
    valid[::5, ::3] = False
    image.flags.writeable = valid.flags.writeable = False
    kinds = set()
    for index in range(100):
        if len(kinds) == 3:
            break
        out, kind = local_exposure(image, seed=42, index=index, epoch=0, box=bounds, valid=valid)
        kinds.add(kind)
        assert np.all(out[~valid] == 114) and np.all(image == 114)
        if kind == "skipped":
            assert out is image
        else:
            assert not np.shares_memory(out, image) and (out[valid] != 114).any()
            assert np.all(out <= 114) if kind == "shadow" else np.all(out >= 114)
    assert kinds == {"skipped", "shadow", "glare"}


def test_actual_loader_cache_and_validation(tmp_path):
    torch = pytest.importorskip("torch")
    root = tmp_path / "train"
    for folder in ("images", "labels"):
        (root / folder).mkdir(parents=True)
    ids = [f"{n}.png" for n in range(7)]
    for n, name in enumerate(ids):
        Image.new("RGB", (147, 79), (100 + n, 115, 132)).save(root / "images" / name)
        (root / "labels" / f"{n}.txt").write_text(
            f"0 0 .2 .8 .3 .8 .4 0 .{3 + n}", encoding="utf-8"
        )
    version = SimpleNamespace(
        split=lambda: SimpleNamespace(ids=lambda part: ids if part == "train" else [])
    )
    job = SimpleNamespace(
        version=version, task="segment", classes=("board",), data_yaml=tmp_path / "data.yaml"
    )
    params = dict(seed=42, imgsz=160, epochs=4)
    regular, no_effect = _training_frames(job, params)
    frames, light = _training_frames(job, {**params, "local_exposure": True})
    assert no_effect is None
    assert all(not arr.flags.writeable for pair in frames for arr in pair)
    # 使用原批次代码，同时验证最后一批不足 4 张、每轮随机排列与所有掩膜。
    left, right = np.random.default_rng(42), np.random.default_rng(42)
    different = False
    for epoch in range(4):
        a = _batches(regular, 4, "cpu", left)
        b = _batches(frames, 4, "cpu", right, exposure=light, epoch=epoch)
        for (x, y, _), (u, v, _) in zip(a, b, strict=True):
            assert torch.equal(y, v) and left.bit_generator.state == right.bit_generator.state
            different |= not torch.equal(x, u)
    assert different and light.evidence()["samples"] == 28
    # 验证路径只读原图，即使误传了增强对象也不能触发采样。
    for (x, y, _), (u, v, _) in zip(
        _batches(regular, 4, "cpu"), _batches(frames, 4, "cpu", exposure=light), strict=True
    ):
        assert torch.equal(x, u) and torch.equal(y, v)
    assert light.evidence()["samples"] == 28


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (42, (522, 526, 2152)),
        (137, (546, 550, 2104)),
        (2026, (496, 554, 2150)),
    ],
)
def test_all_draws_and_independent_replay(seed, expected):
    frame = np.full((7, 15, 3), 114, np.uint8)
    args = dict(seed=seed, imgsz=1536, epochs=32, local_exposure=True)
    light = LocalExposure(args, [(0, 0, 15, 7)] * 100)
    for epoch in range(32):
        for index in reversed(range(100)):
            light(frame, index, epoch)
    report = light.evidence()
    assert tuple(report[k] for k in ("shadow", "glare", "skipped")) == expected
    assert report["samples"] == 3200
    AUDIT["_exposure_counts"](
        {"train": 100, "local_exposure": report},
        args,
        {"local_exposure_sha256": report["source_sha256"]},
    )


def test_missing_or_duplicate_frame():
    light = LocalExposure(dict(seed=42, imgsz=1536, epochs=2), [(0, 0, 4, 4)])
    image = np.full((4, 4, 3), 114, np.uint8)
    light(image, 0, 0)
    with pytest.raises(ConfigError, match="重复"):
        light(image, 0, 0)
    with pytest.raises(ConfigError, match="覆盖"):
        light.evidence()


@pytest.mark.parametrize(
    "changes",
    [
        {"protocol": "other"},
        {"seed": 137},
        {"source_sha256": "x" * 64},
        {"samples": 3201},
        {"shadow": 523, "skipped": 2151},
        {"glare": 526.0},
        {"samples": True},
        {"imgsz": 960},
        {"unused": 1},
    ],
)
def test_reject_bad_counts(changes):
    args = dict(seed=42, imgsz=1536, epochs=32, local_exposure=True)
    info = dict(local_exposure_sha256=DIGEST)
    report = dict(
        protocol="board-local-exposure-v1",
        source_sha256=DIGEST,
        seed=42,
        imgsz=1536,
        samples=3200,
        shadow=522,
        glare=526,
        skipped=2152,
    )
    check = AUDIT["_exposure_counts"]
    with pytest.raises(ValueError, match="局部光照"):
        check({"train": 100, "local_exposure": {**report, **changes}}, args, info)
    with pytest.raises(ValueError, match="局部光照"):
        check({"train": 100}, args, info)
    with pytest.raises(ValueError, match="局部光照"):
        check({"train": 100, "local_exposure": report}, {}, info)


@pytest.mark.parametrize("enabled", [False, True])
def test_roundtrip_archive(workspace, tmp_path, enabled):
    trainer, config, args = _config(enabled)
    framework = config["framework"]
    framework.update(epochs=3, device="cpu", amp="fp32")
    args = trainer.arguments(SimpleNamespace(framework=framework))
    scores = {"union_iou": 0.5, "pixel_precision": 0.75, "pixel_recall": 0.6}
    card = SimpleNamespace(
        arch=ARCH, task="segment", classes=["board"], mlflow_run="synthetic", metrics=scores
    )
    entry = SimpleNamespace(dir=tmp_path, card=card)
    row = {
        **scores,
        "seg_loss": 1.5,
        "bce_loss": 0.8,
        "dice_loss": 0.7,
        "lr": 0.00025,
        "encoder_lr": 0.00004,
    }
    for i in (1, 2, 3):
        append_epoch(tmp_path / "metrics.csv", {"epoch": i, **row})
        append_csv_row(tmp_path / "framework" / "results.csv", {"epoch": i, **row})
    doc = {
        "arch": ARCH,
        "best": {"epoch": 1, "metrics": scores},
        "train": 5,
        "val": 2,
        "updates": 6,
        "selection": "max(union_iou, -epoch)",
        "validation_threshold": 0.5,
        "device": "cpu",
        "shape": [864, 1536],
        "parameters": 123,
        "torch": "2",
        "ultralytics": "8",
        "refinement": {},
    }
    inputs = {
        key + "_sha256": DIGEST for key in ("union_data", "union_train", "union_optim", "decoder")
    }
    if enabled:
        inputs["local_exposure_sha256"] = hash_file(trainer.input_files()["local_exposure"])
        op = LocalExposure(args, [(0, 0, 4, 4)] * 5)
        for epoch in range(3):
            for i in range(5):
                op(np.full((4, 4, 3), 114, np.uint8), i, epoch)
        doc["local_exposure"] = op.evidence()
    write_json(tmp_path / "framework" / "union.json", doc)

    def history(run, key):
        return [SimpleNamespace(step=i, value=row[key]) for i in (1, 2, 3)]

    result = AUDIT["_union_evidence"](
        entry,
        config,
        args,
        inputs,
        {"train": 5, "val": 2},
        SimpleNamespace(get_metric_history=history),
        False,
        refine=True,
    )
    assert ("local_exposure" in result["union"]) is enabled
    assert ("local_exposure" in result["sources"]) is enabled

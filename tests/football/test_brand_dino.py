"""离线合成图。仅测试检索契约，不评估品牌识别精度。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from pitchside_ads.common import paths
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES
from pitchside_ads.models import dino_features as dino

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)


def _stage(**kwargs):
    return STAGES.get("brand-dino")(**kwargs)


def _crop(color=RED, size=(18, 18)):
    return Image.new("RGB", size, color)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ref(root, brand="acme", color=RED, name="logo.png"):
    target = root / name
    target.parent.mkdir(exist_ok=True, parents=True)
    _crop(color).save(target)
    return dict(
        brand_id=brand,
        image=name,
        sha256=_sha(target),
        source="original",
        origin="asset-7",
        split="reference",
    )


def _gallery(root, *entries):
    path = root / "gallery.json"
    path.write_text(
        json.dumps({"schema": "football-brand-gallery-v1", "references": entries}), encoding="utf-8"
    )
    return str(path)


@pytest.fixture
def reader(monkeypatch, tmp_path):
    """可控有符号方向。第六层置零，保证使用末层。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    logs = {"calls": [], "loaded": [], "mode": ""}
    model = tmp_path / dino.FILENAME
    model.write_bytes(b"synthetic-only")
    monkeypatch.setattr(paths, "pretrained_dir", lambda: tmp_path)

    def load(path):
        assert path == model
        logs["loaded"].append(path)
        return {"fixture": True}

    class Reader(torch.nn.Module):
        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled() and x.device.type == "cpu"
            assert x.shape[1:] == (3, 256, 256) and x.dtype == torch.float32
            assert x.min() >= 0 and x.max() <= 1
            logs["calls"].append(len(x))
            if logs["mode"] == "orientation":
                logs["input"] = (x[0] * 255).round().to(torch.uint8)
            r, g, b = x[:, :, 127, 127].unbind(1)
            grid = x.new_zeros(len(x), dino.DIM, 16, 16)
            grid[:, 0] = (r - b)[:, None, None]
            grid[:, 1] = (g - b)[:, None, None]
            if logs["mode"] == "thin":
                # 256×1 横幅仅覆盖第 7 行。让所有补边格具有很强的错误方向。
                grid[:, 1, :7] = grid[:, 1, 8:] = 100
            if logs["mode"] == "nan":
                grid[:, 0] = float("nan")
            if logs["mode"] == "shape":
                grid = grid[..., :-1]
            return torch.zeros_like(grid), grid

    def frozen(state, *, stride):
        assert state == {"fixture": True} and stride == 16
        return Reader()

    monkeypatch.setattr(dino, "read_pretrained", load)
    monkeypatch.setattr(dino, "frozen_reader", frozen)
    return logs


def test_no_gallery_and_no_implicit_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "pretrained_dir", lambda: pytest.fail("不应定位权重"))
    for path in ("", _gallery(tmp_path)):
        stage = _stage(gallery=path)
        assert stage([]) == []
        row, other = stage.match([_crop(), _crop(GREEN)])
        assert row == other and row.reason == "no_gallery"
        assert all(v is None for k, v in row.to_dict().items() if k != "reason")
        assert stage.evidence()["model_sha256"] is None
        for value in ([_crop().convert("RGBA")], [_crop(size=(0, 3))], [None], _crop(), ""):
            with pytest.raises(ConfigError):
                stage(value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch": 0},
        {"batch": True},
        {"device": "cuda"},
        {"device": "cuda:-1"},
        {"threshold": 0.5},
        {"margin": 0.2},
        {"threshold": True, "margin": 0},
        {"threshold": float("nan"), "margin": 0},
        {"threshold": 0, "margin": -0.1},
        {"threshold": -1.1, "margin": 0},
        {"threshold": 1.1, "margin": 0},
        {"threshold": 0, "margin": float("inf")},
        {"threshold": 0, "margin": 2.1},
        {"gallery_sha256": "a" * 64},
        {"excluded_sha256": "a" * 64},
        {"excluded_sha256": ("A" * 64,)},
        {"gallery": None},
        {"weights": None},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ConfigError):
        _stage(**kwargs)


@pytest.mark.parametrize(
    "value",
    [
        "https://example.invalid/a",
        "file:/tmp/a",
        r"\\host\a",
        "//host/a",
        "C:a",
        "../x",
        "dir/NUL",
        "a:b:c",
        "x\x00a",
    ],
)
def test_local_settings_only(value):
    for field in ("gallery", "weights"):
        with pytest.raises(ConfigError):
            _stage(**{field: value})


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"source": "screenshot"},
        {"source": "licensed", "origin": "TEST-01"},
        {"source": "official", "origin": ""},
        {"origin": "https://example.invalid/x"},
        {"brand_id": ""},
        {"image": "../x"},
        {"image": "file:///x"},
        {"image": "//host/img"},
        {"image": r"a\b"},
        {"image": "C:/brands/i.png"},
        {"image": "/tmp/x"},
        {"image": "logos/TEST_01.png"},
        {"image": "测试素材/1.png"},
        {"image": "val/x.png"},
        {"image": "a//b.png"},
        {"image": "./x.png"},
        {"sha256": "abc"},
        {"source": None},
        {"unknown": "x"},
    ],
)
def test_gallery_metadata_rejected(tmp_path, change):
    row = _ref(tmp_path) | change
    with pytest.raises(ConfigError):
        _stage(gallery=_gallery(tmp_path, row))


def test_gallery_integrity_and_external_exclusions(tmp_path):
    item = _ref(tmp_path)
    path = _gallery(tmp_path, item)
    pinned = _sha(path)
    with pytest.raises(ConfigError, match="禁用"):
        _stage(gallery=path, excluded_sha256=(item["sha256"],))
    with pytest.raises(ConfigError, match="重复"):
        _stage(gallery=_gallery(tmp_path, item, item | {"brand_id": "other"}))
    with pytest.raises(ConfigError, match="清单 SHA"):
        _stage(gallery=_gallery(tmp_path, item | {"source": "official"}), gallery_sha256=pinned)
    with pytest.raises(ConfigError):
        _stage(gallery=str(tmp_path / "absent.json"))
    for obj in (
        "",
        "[]",
        "{}",
        '{"schema":"football-brand-gallery-v1","references":[],"references":[]}',
    ):
        Path(path).write_text(obj, encoding="utf-8")
        with pytest.raises(ConfigError):
            _stage(gallery=path)
    folder = tmp_path / "test"
    folder.mkdir()
    with pytest.raises(ConfigError, match="划分"):
        _stage(gallery=_gallery(folder))


def test_suggestion_rejects_without_automatic_confirmation(tmp_path, reader):
    path = _gallery(tmp_path, _ref(tmp_path), _ref(tmp_path, "other", GREEN, "green.png"))
    settings = dict(gallery=path, gallery_sha256=_sha(path))
    policy = dict(min_score=0.7, min_margin=0.1, chroma_floor=0.1)
    lookup = _stage(**settings, suggestion=policy)
    wrong = _crop(GREEN)
    wrong.paste(RED, (7, 7, 11, 11))
    good, opposite, weak, tied = lookup([_crop(), wrong, _crop(BLUE), _crop((255, 255, 0))])
    assert good.best_id == "acme" and good.brand_id is None
    assert opposite.withheld == "color_conflict"
    assert weak.withheld == "low_score" and tied.withheld == "low_margin"
    for match in [opposite, weak, tied]:
        assert match.best_id is match.second_id is match.reference_sha256 is match.brand_id is None
        assert match.score is not None and match.to_dict()["withheld"]
    assert lookup.evidence()["suggestion"] == policy
    assert _stage(**settings)([wrong])[0].best_id == "acme"
    with pytest.raises(ConfigError):
        _stage(**settings, suggestion=policy, threshold=0.7, margin=0.1)
    for bad in [{}, policy | {"min_score": True}, policy | {"min_margin": float("nan")}]:
        with pytest.raises(ConfigError):
            _stage(**settings, suggestion=bad)


def test_content_and_image_boundaries(tmp_path, reader):
    item = _ref(tmp_path)
    path = tmp_path / item["image"]
    path.write_bytes(b"invalid")
    with pytest.raises(ConfigError, match="SHA"):
        _stage(gallery=_gallery(tmp_path, item))
    with pytest.raises(ConfigError, match="解码"):
        _stage(gallery=_gallery(tmp_path, item | {"sha256": _sha(path)}))
    Image.new("RGBA", (5, 5)).save(path)
    with pytest.raises(ConfigError, match="透明"):
        _stage(gallery=_gallery(tmp_path, item | {"sha256": _sha(path)}))
    _crop().save(path, save_all=True, append_images=[_crop(GREEN)])
    with pytest.raises(ConfigError, match="单帧"):
        _stage(gallery=_gallery(tmp_path, item | {"sha256": _sha(path)}))
    item = _ref(tmp_path)
    other = _ref(tmp_path, "other", RED, "other.bmp")
    with pytest.raises(ConfigError, match="像素相同"):
        _stage(gallery=_gallery(tmp_path, item, other))
    assert not reader["loaded"]


def test_aliases_are_not_distinct_brands_and_evidence_is_local(tmp_path, reader):
    a = _ref(tmp_path)
    b = _ref(tmp_path, "acme", (128, 0, 0), "acme/dim.png")
    c = _ref(tmp_path, "nova", GREEN, "nova.png")
    path = _gallery(tmp_path, c, b, a)
    stage = _stage(gallery=path, gallery_sha256=_sha(path), threshold=1, margin=1, batch=2)
    assert reader["calls"] == [2, 1]
    rows = stage([_crop(), _crop(GREEN), _crop(BLUE)])
    assert reader["calls"] == [2, 1, 2, 1] and len(reader["loaded"]) == 1
    assert [row.brand_id for row in rows] == ["acme", "nova", None]
    assert rows[0].reference_sha256 == min(a["sha256"], b["sha256"])
    assert (rows[0].best_id, rows[0].score, rows[0].margin) == ("acme", 1, 1)
    assert rows[0].second_id == "nova" and rows[0].second_score == 0
    assert rows[2].reason == "low_score" and rows[2].score < 0 and rows[2].best_id
    assert stage([_crop(BLUE)]) == rows[2:]
    evidence = stage.evidence()
    assert evidence["gallery_sha256"] == _sha(path) and evidence["gallery_pinned"] is True
    assert evidence["model_sha256"] == dino.SHA256 and evidence["revision"] == dino.REVISION
    assert (evidence["brands"], evidence["references"]) == (2, 3)
    assert str(tmp_path) not in json.dumps([evidence, rows[0].to_dict()], allow_nan=False)
    assert stage([]) == []


def test_rejection_reasons_and_margin(tmp_path, reader):
    a = _ref(tmp_path)
    b = _ref(tmp_path, "nova", GREEN, "green.png")
    single = _stage(gallery=_gallery(tmp_path, a), threshold=-1, margin=0)([_crop()])[0]
    assert single.brand_id is None and single.reason == "single_brand"
    assert single.score == 1 and single.second_id is None and single.margin is None
    path = _gallery(tmp_path, b, a)
    uncalibrated = _stage(gallery=path)([_crop()])[0]
    assert uncalibrated.reason == "uncalibrated" and uncalibrated.brand_id is None
    assert uncalibrated.best_id == "acme" and uncalibrated.margin == 1
    tied = _stage(gallery=path, threshold=-1, margin=0)([_crop((255, 255, 0))])[0]
    assert tied.reason == "tie" and not tied.brand_id and tied.margin == 0
    assert (tied.best_id, tied.second_id) == ("acme", "nova")
    stage = _stage(gallery=path, threshold=0.6, margin=0.15)
    near = stage([_crop((255, 230, 0))])[0]
    assert near.reason == "low_margin" and near.brand_id is None and 0 < near.margin < 0.15
    assert near.best_id == "acme" and near.score == pytest.approx(near.second_score + near.margin)
    c = _ref(tmp_path, "cyan", (0, 255, 255), "cyan.png")
    extreme = _stage(gallery=_gallery(tmp_path, c, a), threshold=1, margin=2)([_crop()])[0]
    assert (extreme.brand_id, extreme.margin, extreme.second_score) == ("acme", 2, -1)


def test_thin_crop_grid_and_invalid_features(tmp_path, reader):
    path = _gallery(tmp_path, _ref(tmp_path), _ref(tmp_path, "nova", GREEN, "green.png"))
    stage = _stage(gallery=path, threshold=1, margin=1, weights=str(tmp_path / dino.FILENAME))
    reader["mode"] = "thin"
    assert stage([_crop(size=(1000, 1))])[0].brand_id == "acme"
    for mode in ("shape", "nan", ""):
        reader["mode"] = mode
        with pytest.raises(ConfigError):
            stage([_crop((0, 0, 0))])
    with pytest.raises(ConfigError):
        stage([_crop().convert("L")])


def test_explicit_gpu_unavailable(tmp_path, reader, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = _gallery(tmp_path, _ref(tmp_path))
    for device in ("0", "cuda:0"):
        with pytest.raises(ConfigError, match="CUDA"):
            _stage(gallery=path, device=device)


def test_exif_orientation_transparency_and_padding(tmp_path, reader):
    item = _ref(tmp_path)
    path = tmp_path / item["image"]
    img = Image.new("RGBA", (64, 32), RED)
    img.paste((*GREEN, 255), (32, 0, 64, 32))
    img.paste((0, 0, 255, 0), (0, 0, 8, 32))
    exif = Image.Exif()
    exif[274] = 6
    img.save(path, exif=exif)
    reader["mode"] = "orientation"
    _stage(gallery=_gallery(tmp_path, item | {"sha256": _sha(path)}))
    x = reader["input"]
    assert tuple(x[:, 64, 127].tolist()) == RED
    assert tuple(x[:, 192, 127].tolist()) == GREEN
    assert tuple(x[:, 128, 2].tolist()) == (114, 114, 114)
    assert tuple(x[:, 2, 128].tolist()) == (114, 114, 114)


def test_duplicate_brand_spelling_and_disguised_test(tmp_path):
    a = _ref(tmp_path)
    b = _ref(tmp_path, "ＡＣＭＥ", GREEN, "second.png")
    with pytest.raises(ConfigError, match="冲突"):
        _stage(gallery=_gallery(tmp_path, a, b))
    with pytest.raises(ConfigError, match="独立来源"):
        _stage(gallery=_gallery(tmp_path, a | {"origin": "ＴＥＳＴ_003"}))


def test_variant_max_and_registry_params(tmp_path, reader):
    a = _ref(tmp_path)
    b = _ref(tmp_path, "acme", GREEN, "word.png")
    c = _ref(tmp_path, "nova", BLUE, "nova.png")
    path = _gallery(tmp_path, a, c, b)
    params = dict(gallery=path, threshold=1, margin=1, excluded_sha256=["1" * 64])
    stage = _stage(**STAGES.check_params("brand-dino", params, where="football.brand"))
    red, green = stage([_crop(), _crop(GREEN)])
    assert (red.brand_id, green.brand_id) == ("acme", "acme")
    assert (red.reference_sha256, green.reference_sha256) == (a["sha256"], b["sha256"])
    assert red.second_id == green.second_id == "nova"


def test_hardlink_rejected(tmp_path, reader):
    item = _ref(tmp_path)
    try:
        (tmp_path / "copy.png").hardlink_to(tmp_path / item["image"])
    except OSError as exc:
        pytest.skip(f"此文件系统不支持硬链接，{exc}")
    with pytest.raises(ConfigError, match="硬链接"):
        _stage(gallery=_gallery(tmp_path, item | {"image": "copy.png"}))

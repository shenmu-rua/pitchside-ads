"""用临时索引图和小型离线包验证 SoccerNet 数据入口。"""

from pathlib import Path
from zipfile import ZipFile

import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.split.registry import SPLITTERS


@pytest.fixture
def reader():
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    return READERS.get("soccernet_board")


def pair(root, make_image, mask, part="train"):
    make_image(root / "images" / part / "000.png", size=(64, 48))
    path = root / "labels" / part / "000.png"
    path.parent.mkdir(parents=True)
    if mask.mode == "P":
        mask.putpalette([0, 0, 0, 255, 255, 255, 0, 255, 0, 255, 0, 0, 128, 128, 128])
    mask.save(path)
    return path


def test_visible_regions_survive_preset_and_yolo_roundtrip(reader, tmp_path, make_image):
    import cv2
    import numpy as np

    mask = Image.new("P", (64, 48))
    draw = ImageDraw.Draw(mask)
    draw.rectangle((0, 3, 58, 32), fill=1)
    draw.rectangle((8, 6, 18, 21), fill=2)
    draw.rectangle((30, 14, 55, 30), fill=3)
    draw.rectangle((31, 3, 35, 12), fill=0)
    draw.rectangle((60, 40, 63, 47), fill=1)
    pair(tmp_path, make_image, mask)
    pair(tmp_path, make_image, Image.new("P", mask.size, 2), "valid")
    pair(tmp_path, make_image, Image.new("P", mask.size, 3), "test")
    data = reader(tmp_path)
    assert SPLITTERS.get("preset")(data.samples) == {
        "train/000.png": "train",
        "valid/000.png": "val",
        "test/000.png": "test",
    }
    test, train, val = data.samples
    assert test.status == val.status == "no_objects"
    assert len(train.objects) == 2 and train.status == "labeled"
    out = tmp_path / "out"
    assert not WRITERS.get("yolo")(
        data.samples, out, images=data.images, task="segment", classes=("board",)
    )
    assert READERS.get("yolo")(out).samples == data.samples
    restored = np.zeros((48, 64), dtype=np.uint8)
    for obj in train.objects:
        assert obj.cls == "board"
        (polygon,) = obj.polygons
        cv2.fillPoly(restored, [np.array(polygon, dtype=np.int32).reshape(-1, 2)], 1)
    assert np.array_equal(restored, np.asarray(mask) == 1)


def test_degenerate_pixels_never_create_false_negatives(reader, tmp_path, make_image, caplog):
    mask = Image.new("P", (64, 48))
    mask.putpixel((1, 1), 1)
    path = pair(tmp_path, make_image, mask)
    with pytest.raises(AnnotationError, match="无法"):
        reader(tmp_path)
    ImageDraw.Draw(mask).rectangle((10, 10, 20, 20), fill=1)
    mask.save(path)
    assert len(reader(tmp_path).samples[0].objects) == 1
    assert "共 1 像素" in caplog.text


@pytest.mark.parametrize(
    ("mode", "size", "value"), [("P", (10, 48), 1), ("L", (64, 48), 1), ("P", (64, 48), 4)]
)
def test_bad_mask(reader, tmp_path, make_image, mode, size, value):
    pair(tmp_path, make_image, Image.new(mode, size, value))
    with pytest.raises(AnnotationError, match="索引色"):
        reader(tmp_path)


def test_missing_corrupt_and_misplaced_masks(reader, tmp_path, make_image):
    with pytest.raises(ConfigError, match="missing_label"):
        reader(tmp_path, missing_label="no_objects")
    make_image(tmp_path / "images/train/000.png")
    with pytest.raises(AnnotationError, match="缺标 1"):
        reader(tmp_path)
    mask = pair(tmp_path, make_image, Image.new("P", (64, 48)))
    mask.write_bytes(b"broken")
    with pytest.raises(AnnotationError, match="读取失败"):
        reader(tmp_path)
    pair(tmp_path, make_image, Image.new("P", (64, 48)), "misc")
    with pytest.raises(AnnotationError, match="分区"):
        reader(tmp_path)


def test_optional_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(READERS, "missing", lambda name: ["cv2"])
    with pytest.raises(ConfigError, match="infer"):
        READERS.get("soccernet_board")(tmp_path)


@pytest.fixture
def archives(tmp_path, workspace, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import import_soccernet as script

    monkeypatch.setattr(script, "FRAMES_PER_SPLIT", 1)
    for part in ("train", "valid", "test"):
        archive = tmp_path / f"{part}.zip"
        with ZipFile(archive, "w") as z:
            for folder in ("images", "labels"):
                z.writestr(f"{folder}/000.png", f"{part}/{folder}".encode())
        monkeypatch.setitem(script.ARCHIVES, part, hash_file(archive))

    def invoke(*args):
        return CliRunner().invoke(script.main, [str(tmp_path), *args])

    return invoke, workspace / "data/raw/football-board-sn"


def test_import_and_readonly_verification(archives):
    invoke, dest = archives
    assert invoke("--verify").exit_code == 1 and not dest.exists()
    assert invoke().exit_code == 0
    assert (dest / "images/valid/000.png").read_bytes() == b"valid/images"
    before = fingerprint_folder(dest)
    assert invoke("--verify").exit_code == 0
    assert invoke().exit_code == 1
    assert fingerprint_folder(dest) == before
    extra = dest / "labels/train/100.png"
    extra.write_bytes(b"third party")
    assert "清单不符" in invoke("--verify").output
    extra.unlink()
    (dest / "source.json").write_text("{}", encoding="utf-8")
    assert "来源不符" in invoke("--verify").output
    label = dest / "labels/test/000.png"
    label.write_bytes(b"changed")
    result = invoke("--verify")
    assert result.exit_code == 1 and "labels/test/000.png" in result.output
    assert label.read_bytes() == b"changed"


def test_failed_import_is_atomic(archives, tmp_path):
    invoke, dest = archives
    archive = tmp_path / "test.zip"
    archive.write_bytes(b"changed")
    assert "SHA-256" in invoke().output
    assert not dest.exists()
    archive.unlink()
    assert "缺少压缩包" in invoke().output
    assert not dest.exists()


def test_mask_decoder_fallback_failure_is_scoped_to_sample(
    reader, tmp_path, make_image, monkeypatch
):
    path = pair(tmp_path, make_image, Image.new("P", (64, 48)))
    original = Image.open

    def decode(file):
        if file == path:
            raise ModuleNotFoundError("optional codec")
        return original(file)

    monkeypatch.setattr(Image, "open", decode)
    with pytest.raises(AnnotationError, match=r"000\.png 掩膜读取失败"):
        reader(tmp_path)

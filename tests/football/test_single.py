"""独立模型包单图推理。合成权重不交给真实训练框架。"""

import json
import os
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image, ImageOps

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.eval import logo_obb
from pitchside_ads.football import bundle, inference, single

HERE = Path(__file__).resolve().parent
fixtures = run_path(str(HERE / "test_bundle.py"))
boards, source = fixtures["boards"], fixtures["source"]
if find_spec("cv2") is not None:
    pilot = run_path(str(HERE.parent / "eval/test_logo_obb.py"))["pilot"]
main = run_path(str(HERE.parents[1] / "scripts/predict_football.py"))["main"]


@pytest.fixture
def packed(source, tmp_path):
    val, dest, choice = source
    bundle.pack(val["model"], val["ref"], dest, choice=choice)
    image = tmp_path / "测试 图.png"
    Image.new("RGB", (12, 8), (13, 23, 55)).save(image)
    return dest, image, tmp_path / "prediction", choice


def patch_mask(monkeypatch, fn):
    def load(entry, **params):
        assert params["device"] == "cpu"
        return SimpleNamespace(mask_device="cpu", predict_masks=fn)

    monkeypatch.setattr(inference, "load_predictor", load)


@pytest.mark.parametrize("empty", [True, False])
def test_mask_cli_holes_and_atomic_output(packed, monkeypatch, empty):
    dest, image, out, choice = packed
    mask = np.zeros((8, 12), np.uint8)
    if not empty:
        mask[2:7, 3:10] = 1
        mask[4, 5:7] = 0
    patch_mask(
        monkeypatch,
        lambda path: [] if empty else [("board", 0.8, mask), ("board", 0.799, np.ones_like(mask))],
    )
    before = fingerprint_folder(dest)
    args = [str(dest), str(image), "--output", str(out), "--choice", str(choice)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    doc = json.loads(result.output)
    assert doc == read_json(out / "prediction.json")
    assert doc["size"] == [12, 8] and doc["threshold"] == 0.8
    assert doc["input_sha256"] == hash_file(image) and doc["board_pixels"] == int(mask.sum())
    assert doc["area_fraction"] == pytest.approx(mask.mean())
    assert doc["overlay_sha256"] == hash_file(out / "overlay.png")
    assert doc["mask_sha256"] == hash_file(out / "mask.png")
    assert doc["manifest_sha256"] == hash_file(dest / "manifest.json")
    assert doc["calibration_sha256"] == hash_file(dest / "calibration.json")
    assert doc["choice_sha256"] == hash_file(choice)
    assert doc["normalized_png"] is False
    with Image.open(out / "mask.png") as gray, Image.open(out / "overlay.png") as overlay:
        np.testing.assert_array_equal(gray, mask * 255)
        changed = (np.asarray(overlay) != [13, 23, 55]).any(axis=-1)
        np.testing.assert_array_equal(changed, mask > 0)
    prior = fingerprint_folder(out)
    again = CliRunner().invoke(main, args)
    assert again.exit_code and "已经存在" in again.output
    assert (prior, before) == (fingerprint_folder(out), fingerprint_folder(dest))


def test_exif_orientation_shared_with_model_and_temporary_png_removed(packed, monkeypatch):
    dest, image, out, _ = packed
    jpeg = image.with_suffix(".jpg")
    orientation = Image.Exif()
    orientation[274] = 6
    original = Image.new("RGB", (12, 8), "navy")
    original.putpixel((0, 0), (240, 200, 70))
    original.save(jpeg, exif=orientation)
    used = []
    with Image.open(jpeg) as photo:
        expected = np.array(ImageOps.exif_transpose(photo))

    def predict(path):
        used.append(path)
        assert path.suffix == ".png"
        with Image.open(path) as tmp:
            np.testing.assert_array_equal(tmp, expected)
        return []

    patch_mask(monkeypatch, predict)
    result = single.predict_image(dest, jpeg, out)
    assert result["size"] == [8, 12] and result["normalized_png"]
    assert "choice_sha256" not in result
    assert len(used) == 1 and not used[0].exists()
    with Image.open(out / "overlay.png") as overlay:
        np.testing.assert_array_equal(overlay, expected)


@pytest.mark.skipif(find_spec("cv2") is None, reason="OBB 需要 OpenCV")
def test_crop_quads_in_order_without_rounding(pilot, monkeypatch, tmp_path):
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    dest = tmp_path / "crop"
    bundle.pack(val["model"], val["ref"], dest)
    image = tmp_path / "crop.png"
    Image.new("RGB", (130, 60)).save(image)
    coords = (10.2, 20, 55, 10, 56, 30, 11.2, 40)

    def load(*args, **kwargs):
        return SimpleNamespace(
            obb_device="cpu",
            predict_quads=lambda path: [("logo", score, coords) for score in (0.79, 0.8, 0.9)],
        )

    monkeypatch.setattr(inference, "load_predictor", load)
    out = tmp_path / "result"
    record = single.predict_image(dest, image, out)
    assert record["coordinates"] == "crop_pixels"
    assert record["instances"] == 2
    assert record["detections"] == [{"quad": list(coords), "score": s} for s in (0.9, 0.8)]
    assert not (out / "mask.png").exists()
    assert record == read_json(out / "prediction.json")
    with Image.open(out / "overlay.png") as overlay:
        assert overlay.size == (130, 60) and overlay.getbbox()


def test_no_publication_if_original_or_weights_changed(packed, monkeypatch):
    dest, image, out, _ = packed

    def predict(path):
        image.write_bytes(b"replaced")
        return []

    patch_mask(monkeypatch, predict)
    with pytest.raises(ConfigError, match="发生变化"):
        single.predict_image(dest, image, out)
    assert not out.exists()


def test_reject_unsafe_output_device_invalid_path_and_multiple_frames(packed):
    dest, image, out, _ = packed
    with pytest.raises(ConfigError, match="包内"):
        single.predict_image(dest, image, dest / "new")
    with pytest.raises(ConfigError, match="单个"):
        single.predict_image(dest, image, out, device="0,1")
    with pytest.raises(ConfigError, match="本地"):
        single.predict_image(dest, dest, out)
    animation = image.with_suffix(".tiff")
    Image.new("RGB", (3, 2)).save(
        animation, save_all=True, append_images=[Image.new("RGB", (3, 2), "red")]
    )
    with pytest.raises(ConfigError, match="多帧"):
        single.predict_image(dest, animation, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "name", ["model.json", "calibration.json", "manifest.json", "choice", "best.pt"]
)
@pytest.mark.parametrize("remove", [False, True])
def test_do_not_publish_when_bundle_or_choice_changes(packed, monkeypatch, name, remove):
    dest, image, out, choice = packed
    target = choice if name == "choice" else dest / name

    def predict(path):
        if remove:
            target.unlink()
        else:
            target.write_bytes(b"{}")
        return []

    patch_mask(monkeypatch, predict)
    with pytest.raises(ConfigError, match="发生变化"):
        single.predict_image(dest, image, out, choice=choice)
    assert not out.exists()


@pytest.fixture(scope="module")
def framework_imread():
    # 在 boards 用合成模型临时替代 ultralytics 之前，取出真实的本地解码器。
    return pytest.importorskip("ultralytics.utils.patches").imread


@pytest.mark.parametrize("kind", ["gray16", "cmyk", "exif"])
def test_normalized_pixels_match_validation(framework_imread, packed, monkeypatch, kind):
    from pitchside_ads.models.predictors.yolo import UltralyticsPredictor

    imread = framework_imread
    dest, image, out, _ = packed
    if kind == "gray16":
        Image.fromarray(np.arange(96, dtype=np.uint16).reshape(8, 12) * 680).save(image)
    else:
        image = image.with_suffix(".jpg")
        colored = Image.new("RGB", (12, 8), (97, 47, 210))
        colored.putpixel((0, 0), (220, 240, 70))
        if kind == "cmyk":
            colored.convert("CMYK").save(image)
        else:
            orientation = Image.Exif()
            orientation[274] = 6
            colored.save(image, exif=orientation)
    expected = imread(str(image))
    seen = []

    def predict(path):
        seen.append(path)
        np.testing.assert_array_equal(imread(str(path)), expected)
        return []

    def load(entry, **params):
        runner = UltralyticsPredictor(entry, **params)
        runner.mask_device = "cpu"
        runner.predict_masks = predict
        return runner

    monkeypatch.setattr(inference, "load_predictor", load)
    doc = single.predict_image(dest, image, out)
    assert doc["normalized_png"] and len(seen) == 1 and not seen[0].exists()
    with Image.open(out / "overlay.png") as overlay:
        np.testing.assert_array_equal(overlay, expected[:, :, ::-1])


@pytest.mark.parametrize("fail", [False, True])
def test_cli_is_offline_and_restores_settings(packed, monkeypatch, fail):
    dest, image, out, _ = packed
    monkeypatch.setenv("YOLO_OFFLINE", "false")
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(dest))
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    locations = []

    def load(entry, **params):
        assert os.environ["YOLO_OFFLINE"] == "true"
        assert os.environ["YOLO_AUTOINSTALL"] == "false"
        temp = Path(os.environ["YOLO_CONFIG_DIR"])
        assert temp.is_dir() and temp != dest and Path(os.environ["MPLCONFIGDIR"]) == temp
        locations.append(temp)
        (temp / "settings.json").write_text("{}", encoding="utf-8")
        if fail:
            raise ConfigError("模拟加载失败")
        return SimpleNamespace(mask_device="cpu", predict_masks=lambda path: [])

    monkeypatch.setattr(inference, "load_predictor", load)
    args = [str(dest), str(image), "--output", str(out)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == int(fail), result.output
    assert len(locations) == 1 and not locations[0].exists()
    assert os.environ["YOLO_OFFLINE"] == "false"
    assert os.environ["YOLO_CONFIG_DIR"] == str(dest)
    assert "YOLO_AUTOINSTALL" not in os.environ and "MPLCONFIGDIR" not in os.environ
    assert out.exists() is not fail

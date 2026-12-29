"""演示文字图库的兼容性、独立来源及失败保护。"""

from collections import Counter
from pathlib import Path
from runpy import run_path

import pytest
from click import ClickException
from click.testing import CliRunner
from PIL import ImageFont

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.brand_gallery import read_gallery


@pytest.fixture
def gallery_command(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts/build_demo_gallery.py"
    command = run_path(str(script))["main"]
    weights = tmp_path / "dinov2-small.bin"
    weights.write_bytes(b"synthetic")
    namespace = command.callback.__globals__
    monkeypatch.setitem(namespace, "pretrained_dir", lambda: tmp_path)
    monkeypatch.setitem(namespace, "SHA256", hash_file(weights))
    font = ImageFont.load_default(size=72)
    monkeypatch.setattr(ImageFont, "truetype", lambda *_: font)
    return command


def test_compatible_uncalibrated_expansion(tmp_path, gallery_command):
    def generate(name, *args):
        output = tmp_path / name
        result = CliRunner().invoke(gallery_command, [str(output), *args])
        assert result.exit_code == 0, result.exception
        config = read_json(output / "config.json")["galleries"]["sponsors"]
        assert set(config) == {"gallery", "weights", "gallery_sha256"}
        path = output / config["gallery"]
        _, refs = read_gallery(str(path), config["gallery_sha256"], ())
        assert all(
            row["source"] == "original" and row["origin"].startswith("typeset-v1-")
            for row in read_json(path)["references"]
        )
        return {(ref.brand_id, ref.sha256) for ref in refs}

    baseline = generate("baseline")
    expanded = generate("expanded", "--expanded")
    assert len(baseline) == 30 and baseline < expanded
    assert len(expanded) == 100
    extra = generate("extra", "--extra-brands")
    narrow = generate("narrow", "--narrow")
    assert len(extra) == 50 and len(narrow) == 60
    assert extra & narrow == baseline
    assert extra | narrow < expanded
    assert set(Counter(key for key, _ in expanded).values()) == {4}
    broadcast = generate("broadcast", "--broadcast")
    assert baseline < broadcast
    assert Counter(key for key, _ in broadcast - baseline) == {
        "hisense": 2,
        "budweiser": 1,
        "crypto.com": 1,
    }
    assert generate("combined", "--expanded", "--broadcast") == expanded | broadcast


def test_broadcast_missing_font_is_atomic(tmp_path, gallery_command, monkeypatch):
    original = ImageFont.truetype

    def load(name, size):
        if name == "missing.ttf":
            raise OSError("missing font")
        return original(name, size)

    monkeypatch.setattr(ImageFont, "truetype", load)
    target = tmp_path / "gallery"
    args = [str(target), "--script-font", "missing.ttf"]
    result = CliRunner().invoke(gallery_command, [*args, "--broadcast"])
    assert result.exit_code and "字体" in result.output and not target.exists()
    assert CliRunner().invoke(gallery_command, args).exit_code == 0


def test_cup_is_separate_and_uncalibrated(tmp_path, gallery_command):
    runner = CliRunner()
    target = tmp_path / "cup"
    args = [str(target), "--cup"]
    for option in ("--expanded", "--broadcast", "--narrow", "--extra-brands"):
        result = runner.invoke(gallery_command, [*args, option])
        assert result.exit_code and "独立图库" in result.output and not target.exists()
    result = runner.invoke(gallery_command, args)
    assert result.exit_code == 0, result.exception
    galleries = read_json(target / "config.json")["galleries"]
    assert set(galleries) == {"cup"}
    entry = galleries["cup"]
    assert set(entry) == {"gallery", "gallery_sha256", "weights"}
    _, refs = read_gallery(str(target / entry["gallery"]), entry["gallery_sha256"], ())
    counts = Counter(ref.brand_id for ref in refs)
    assert len(counts) == 14 and len(refs) == 80
    assert counts["ebro"] == 12 and counts["code-red"] == 8
    assert counts["hsn"] == 6 and counts["rodilla"] == 4
    assert {"ebro", "taco-bell", "nescafe"} <= counts.keys()
    assert not counts.keys() & gallery_command.callback.__globals__["NAMES"].keys()


def test_failed_build_preserves_output(tmp_path, gallery_command):
    runner = CliRunner()
    output = tmp_path / "gallery"
    (tmp_path / "dinov2-small.bin").write_bytes(b"changed")
    result = runner.invoke(gallery_command, [str(output), "--expanded"])
    assert result.exit_code and "DINOv2" in result.output and not output.exists()
    output.mkdir()
    marker = output / "old"
    marker.write_bytes(b"original")
    result = runner.invoke(gallery_command, [str(output), "--expanded"])
    assert isinstance(result.exception, ConfigError)
    assert marker.read_bytes() == b"original"


def test_additions_are_isolated(tmp_path, gallery_command):
    namespace = gallery_command.callback.__globals__
    build = namespace["build"]
    weights = tmp_path / "dinov2-small.bin"
    for invalid in ("../escape", "hisense", "Hisense"):
        with pytest.raises(ClickException, match="品牌编号"):
            build(tmp_path, "", weights, additional={invalid: ("Oops", "black")})
    build(tmp_path, "", weights, additional={"example": ("Example", "black")})
    assert len(read_json(tmp_path / "gallery.json")["references"]) == 32
    assert "example" not in namespace["NAMES"]

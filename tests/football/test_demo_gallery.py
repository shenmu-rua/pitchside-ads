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

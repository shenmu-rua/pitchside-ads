"""复核发布版本、质检证据、冻结分组和插件发现。"""

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.config import load_dataset_config, parse_dataset_config
from pitchside_ads.data.core.version import verify_version
from pitchside_ads.data.pipeline import prepare
from pitchside_ads.data.reports import distribution
from pitchside_ads.data.split.service import split_samples
from pitchside_ads.data.validate.registry import CHECKS


def publish():
    with start_run("data", dataset="helmet") as run:
        return prepare(load_dataset_config("helmet"), run=run).version


def test_reports_survive_run_cleanup(workspace, raw_helmet):
    version = publish()
    (workspace / "runs" / version.info["quality"]["report"]).unlink()
    result = CliRunner().invoke(cli, ["data", "report", "helmet", version.version])
    assert result.exit_code == 0, result.output
    [folder] = (workspace / "runs/helmet/report").iterdir()
    stats = read_json(folder / "distribution.json")["parts"]
    assert stats["all"] == distribution(raw_helmet, ["helmet", "head"])
    assert stats["all"]["images"] == sum(stats[k]["images"] for k in ("train", "val", "test"))
    assert sum(map(sum, stats["all"]["centers_5x5"])) == stats["all"]["objects"]
    assert read_json(folder / "quality.json")["detail"]["audit"]["after"]["images"] == len(
        raw_helmet
    )
    assert all((folder / name).stat().st_size for name in ("quality.md", "distribution.md"))


def test_reject_changed_quality_and_settings(workspace, raw_helmet):
    version = publish()
    original = version.info["fingerprints"].pop("raw")
    assert any("原始指纹" in s for s in verify_version(version))
    version.info["fingerprints"]["raw"] = original
    version.info["settings"]["task"] = "segment"
    assert any("配置" in s for s in verify_version(version))
    (version.path / "quality.json").write_text("{}", encoding="utf8")
    response = CliRunner().invoke(cli, ["data", "report", "helmet"])
    assert response.exit_code == 1 and "quality.json" in response.stderr


def test_group_freeze_preserves_whole_groups(many_samples):
    samples = many_samples(100)
    cfg = parse_dataset_config(
        {
            "name": "sample",
            "classes": ["helmet", "head"],
            "source": {"dir": "sample", "format": "voc"},
            "split": {"method": "group", "params": {"ratios": [0.01, 0.01, 0.98]}},
        },
        name="sample",
        where="sample",
    )
    frozen = {s.id for s in samples if s.id.startswith("site01/")}
    split = split_samples(cfg, samples, frozen_test=frozen).split
    assert set(split.ids("test")) == frozen
    for prefix in {s.id.split("/")[0] for s in samples}:
        assert (
            len({part for key, part in split.assignment.items() if key.startswith(prefix + "/")})
            == 1
        )
    for invalid in [frozen | {"site01/missing.jpg"}, frozen - {sorted(frozen)[0]}]:
        with pytest.raises(ConfigError, match="冻结"):
            split_samples(cfg, samples, frozen_test=invalid)


def test_doctor_detects_failed_plugins(workspace, monkeypatch):
    runner = CliRunner()
    assert runner.invoke(cli, ["registry", "doctor"]).exit_code == 0
    monkeypatch.setitem(CHECKS.broken, "test_module", "import failed")
    result = runner.invoke(cli, ["registry", "doctor"])
    assert result.exit_code == 1 and "test_module" in result.stderr

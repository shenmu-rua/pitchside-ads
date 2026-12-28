"""在合成版本上检查通用命令的测试分区限制，不加载模型。"""

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli, model_cmd
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.model import Sample, Split
from pitchside_ads.eval import board_masks, board_negatives, gate, service
from pitchside_ads.eval.football_holdout import BOARD, LOGO


def _unexpected(*args, **kwargs):
    pytest.fail("限制应在取测试样本、加载预测器、导出或启动测速之前生效")


@pytest.fixture(params=[BOARD, LOGO])
def released(request, workspace, monkeypatch):
    name, version = request.param.split("@")
    category = "board" if request.param == BOARD else "logo"
    card = SimpleNamespace(dataset=request.param, classes=[category])
    model = SimpleNamespace(card=card)
    data = SimpleNamespace(dataset=name, version=version, path=workspace)
    monkeypatch.setattr(gate, "find_model", lambda key: model)
    monkeypatch.setattr(gate, "verify_weights", lambda entry: [])
    monkeypatch.setattr(gate, "_resolve", lambda key, problems: data)
    monkeypatch.setattr(gate, "verify_version", _unexpected)
    monkeypatch.setattr(model_cmd, "find_model", lambda key: model)
    monkeypatch.setattr(model_cmd, "load_version", _unexpected)
    monkeypatch.setattr(model_cmd, "run_export", _unexpected)
    monkeypatch.setattr(model_cmd, "start_run", _unexpected)
    monkeypatch.setattr(service, "load_predictor", _unexpected)
    return model, data


@pytest.mark.parametrize("other", [False, True])
def test_generic_eval_blocks_resolved_test_version(released, other):
    model, data = released
    args = ["eval", "run", "example"]
    if other:
        model.card.dataset = "another@version"
        args += ["--data", data.dataset, "--allow-other-data", "--part", "test"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1 and "--part val" in result.output
    target = gate.EvalTarget(model, data, "test", [], data.path)
    with pytest.raises(ConfigError, match="预注册"):
        service.run_eval(target, service.EvalParams(), run=None)


def test_specialized_or_archive_access_and_generic_val_remain_available(released, monkeypatch):
    model, data = released
    data.info = {"settings": {"classes": model.card.classes}, "export": {"data_yaml": "data.yaml"}}
    data.split = lambda: Split("preset", {}, {"a.png": "val", "b.png": "test"})
    data.samples = lambda: [Sample(s, 1, 1, "no_objects") for s in ("a.png", "b.png")]
    monkeypatch.setattr(gate, "verify_version", lambda version, deep: [])
    assert gate.check_gate("example", part="val", generic=True).samples[0].id == "a.png"
    assert gate.check_gate("example", part="test").samples[0].id == "b.png"
    data.version = "another"
    model.card.dataset = f"{data.dataset}@{data.version}"
    assert gate.check_gate("example", generic=True).samples[0].id == "b.png"


def test_bench_and_export_do_not_take_holdout_images(released, monkeypatch):
    model, _ = released
    for args in (["bench", "example"], ["export", "example", "--format", "onnx"]):
        result = CliRunner().invoke(cli, ["model", *args])
        assert result.exit_code == 1 and "scripts/benchmark_football.py" in result.output
    with pytest.raises(ConfigError, match="预注册"):
        model_cmd.test_images(model, 1)

    def dry_export(*args, **kwargs):
        raise ConfigError("已到达导出器")

    monkeypatch.setattr(model_cmd, "run_export", dry_export)
    args = ["model", "export", "example", "--format", "onnx", "--check-images", "0"]
    assert "已到达导出器" in CliRunner().invoke(cli, args).output


def test_fixed_negatives_require_the_corresponding_release(workspace, monkeypatch):
    monkeypatch.setattr(board_negatives, "check_gate", lambda model, part: object())
    monkeypatch.setattr(board_masks, "_source", lambda target: (None, {"dataset": "board@other"}))
    monkeypatch.setattr(board_masks, "_calibration", _unexpected)
    monkeypatch.setattr(board_negatives, "_inputs", _unexpected)
    with pytest.raises(ConfigError, match="固定无栏清单"):
        board_negatives.evaluate_board_negatives("example", calibration="fixture")

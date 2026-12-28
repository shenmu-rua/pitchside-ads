"""推理阈值只能在验证集上选（ADR 0026）：测试集的评估不能写回阈值。"""

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.runs import list_runs
from pitchside_ads.eval import thresholds
from pitchside_ads.models.catalog import find_model


def test_simulated_validation_cannot_update_real_card(monkeypatch):
    card = SimpleNamespace(simulated=False, dataset="sample@v1")
    monkeypatch.setattr(thresholds, "find_model", lambda ref: SimpleNamespace(card=card))
    with pytest.raises(thresholds.ThresholdSourceError, match="模拟"):
        thresholds.check_threshold_source(
            dict(model="m", dataset=card.dataset, part="val", simulated=True)
        )


def test_test_set_evaluation_cannot_set_thresholds(trained_model):
    """在测试集上评估（默认）后要求写回阈值：拒绝，说明改用验证集；模型说明不变。"""
    runner = CliRunner()
    assert runner.invoke(cli, ["eval", "run", trained_model.card.ref]).exit_code == 0
    [record] = list_runs(stage="eval")
    result = runner.invoke(cli, ["eval", "errors", record["ref"], "--apply-thresholds"])
    assert result.exit_code == 1
    assert "验证集" in result.stderr and "--part val" in result.stderr
    assert find_model(trained_model.card.ref).card.thresholds == {}


def test_error_analysis_without_writing_still_works_on_the_test_set(trained_model):
    """只做错误分析、不写回阈值时，测试集照样可以看。"""
    runner = CliRunner()
    runner.invoke(cli, ["eval", "run", trained_model.card.ref])
    [record] = list_runs(stage="eval")
    assert runner.invoke(cli, ["eval", "errors", record["ref"]]).exit_code == 0

"""pitchside eval run：默认在训练时版本的测试集上评估；核对不通过时逐条列出问题。"""

from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.runs import list_runs


def test_eval_run_reports_metrics_and_where_files_are(trained_model, workspace):
    """评估成功：输出每类 AP、按大小、混淆矩阵，以及预测和指标文件的位置；实际参数写进 config.yaml。"""
    result = CliRunner().invoke(cli, ["eval", "run", trained_model.card.ref])
    assert result.exit_code == 0, result.output
    assert (
        "AP50-95" in result.stdout
        and "混淆矩阵" in result.stdout
        and "predictions.jsonl" in result.stdout
    )
    [record] = list_runs(stage="eval")
    config = read_yaml(workspace / "runs" / record["ref"] / "config.yaml")
    assert config["params"]["conf"] == 0.001 and config["part"] == "test"


def test_eval_run_lists_gate_problems(trained_model, other_version, workspace):
    """核对不通过：逐条编号列出，退出码 1，不留评估运行。"""
    swapped = other_version(("head", "helmet"))
    result = CliRunner().invoke(
        cli, ["eval", "run", trained_model.card.ref, "--data", f"helmet@{swapped.version}"]
    )
    assert result.exit_code == 1 and "  1. " in result.stdout and "  2. " in result.stdout
    assert list_runs(stage="eval") == []

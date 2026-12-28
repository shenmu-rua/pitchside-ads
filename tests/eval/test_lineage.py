"""来源追溯：从一次评估顺着 inputs 一路追到原始数据；某数据集最近一次成功的运行。"""

from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.run import start_run
from pitchside_ads.common.runs import latest_run, lineage, list_runs


def test_lineage_walks_inputs_up_to_the_raw_data(trained_model, dataset_version):
    """评估 → 模型（训练运行）→ 数据处理运行 → 原始数据的指纹；版本编号、指纹是叶子。"""
    with start_run("data", dataset="helmet") as data_run:
        data_run.add_input("raw", "fp1:sha256:91ce07")
    with start_run("train", dataset="helmet") as train_run:  # 模拟一次记着数据处理运行的训练
        train_run.add_input("dataset", f"helmet@{dataset_version.version}")
        train_run.add_input("data_run", data_run.ref)
    with start_run("eval", dataset="helmet") as eval_run:
        eval_run.add_input("model", train_run.ref)
    root = lineage(eval_run.ref)
    [model] = root.children
    assert (model.name, model.value, model.record["stage"]) == ("model", train_run.ref, "train")
    [dataset, data] = model.children
    assert dataset.record is None and data.record["stage"] == "data"
    assert data.children[0].value == "fp1:sha256:91ce07"
    output = CliRunner().invoke(cli, ["runs", "show", eval_run.ref, "--lineage"]).stdout
    assert (
        output.splitlines()[0].startswith(eval_run.ref) and "└── raw: fp1:sha256:91ce07" in output
    )


def test_latest_run_needs_a_dataset(trained_model):
    """最近一次成功的运行：必须指定数据集；失败的运行不算。"""
    assert latest_run(dataset="helmet", stage="train")["ref"] == trained_model.card.ref
    assert latest_run(dataset="fire", stage="train") is None
    result = CliRunner().invoke(cli, ["runs", "latest", "helmet", "--stage", "train"])
    assert result.stdout.strip() == trained_model.card.ref
    assert CliRunner().invoke(cli, ["runs", "latest", "fire", "--stage", "train"]).exit_code == 1
    assert len(list_runs(dataset="helmet", stage="train")) == 1

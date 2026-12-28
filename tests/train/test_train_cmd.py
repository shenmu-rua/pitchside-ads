"""pitchside train check / run：预检一次列全问题、不留记录；训练成功后给出指标、权重和每轮指标的位置。"""

from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.fileio import read_json, read_yaml
from pitchside_ads.common.run import start_run
from pitchside_ads.common.runs import list_runs
from pitchside_ads.models.card import read_card

DEMO = "dataset: helmet@latest\ntrainer: demo\nframework: {epochs: 3}\ntracking: {mlflow: false}\n"


def test_train_check_lists_problems_and_leaves_no_run(dataset_version, write_recipe, workspace):
    """预检有问题：逐条编号列出，退出码 1；不训练，也不留运行记录。"""
    write_recipe("helmet-demo", DEMO.replace("{epochs: 3}", "{epochs: 0, imgsize: 320}"))
    result = CliRunner().invoke(cli, ["train", "check", "helmet-demo"])
    assert result.exit_code == 1
    assert (
        "  1. " in result.stdout
        and "  2. " in result.stdout
        and "预检发现 2 个问题" in result.stderr
    )
    assert not (workspace / "runs" / "helmet" / "train").exists()


def test_train_check_shows_the_locked_dataset_and_overrides(dataset_version, write_recipe):
    """预检通过：显示锁定的数据集版本和覆盖项。"""
    write_recipe("helmet-demo", DEMO)
    result = CliRunner().invoke(
        cli, ["train", "check", "helmet-demo", "--set", "framework.epochs=2"]
    )
    assert result.exit_code == 0, result.output
    assert f"helmet@{dataset_version.version}（配方里写的是 helmet@latest）" in result.stdout
    assert "覆盖：framework.epochs 3 → 2（--set）" in result.stdout


def test_train_run_reports_where_things_are(dataset_version, write_recipe):
    """训练成功：输出运行引用、最好一轮的指标、权重和每轮指标的位置。"""
    write_recipe("helmet-demo", DEMO)
    result = CliRunner().invoke(cli, ["train", "run", "helmet-demo", "--set", "framework.epochs=2"])
    assert result.exit_code == 0, result.output
    assert (
        "训练完成：helmet/train/" in result.stdout and "framework/weights/best.pt" in result.stdout
    )


# ---------------------------------------------------------------- pitchside train rerun
def test_rerun_uses_the_actual_config_and_the_locked_version(
    dataset_version, write_recipe, workspace
):
    """复现：读原运行实际生效的配置，数据集锁定在当时的版本；配方后来改了也不受影响（SRS FR-TRAIN-09）。"""
    write_recipe("helmet-demo", DEMO)
    runner = CliRunner()
    assert (
        runner.invoke(cli, ["train", "run", "helmet-demo", "--set", "framework.epochs=2"]).exit_code
        == 0
    )
    [first] = list_runs(stage="train")
    write_recipe("helmet-demo", DEMO.replace("epochs: 3", "epochs: 9"))  # 配方后来改了
    result = runner.invoke(cli, ["train", "rerun", first["ref"]])
    assert result.exit_code == 0, result.output
    second = next(r for r in list_runs(stage="train") if r["ref"] != first["ref"])
    folder = {r["ref"]: workspace / "runs" / r["ref"] for r in (first, second)}
    assert read_yaml(folder[second["ref"]] / "config.yaml") == read_yaml(
        folder[first["ref"]] / "config.yaml"
    )
    info = read_json(folder[second["ref"]] / "run.json")
    assert info["inputs"]["rerun_of"] == first["ref"]
    assert (
        info["inputs"]["dataset"]
        == read_json(folder[first["ref"]] / "run.json")["inputs"]["dataset"]
    )
    # demo 训练器是确定的：复现出来的权重和原来的一模一样
    assert (
        read_card(folder[second["ref"]]).weights["md5"]
        == read_card(folder[first["ref"]]).weights["md5"]
    )


def test_rerun_only_reproduces_training(dataset_version, workspace):
    """不是训练运行（比如数据处理）：报错并说明。"""
    with start_run("data", dataset="helmet"):
        pass
    [record] = list_runs(stage="data")
    result = CliRunner().invoke(cli, ["train", "rerun", record["ref"]])
    assert result.exit_code == 1 and "不是训练运行" in result.stderr

"""pitchside infer run：推理是一次运行；输出分段耗时表；没有阈值时报错并提示先选阈值。"""

from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.runs import list_runs
from pitchside_ads.models.card import write_card
from pitchside_ads.models.catalog import find_model

CONFIG = "source: {type: folder, params: {path: pics/images}}\nmodel: helmet-demo-n-20261214-1000\noutputs: [json, images]\n"


def write_config(workspace, text=CONFIG):
    path = workspace / "configs" / "infer" / "pics.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_infer_run_reports_stage_times(workspace, demo_model, labeled_images):
    """推理完成：给出帧数、帧率和分段耗时表；实际用的后端与阈值写进 config.yaml。"""
    write_config(workspace)
    result = CliRunner().invoke(cli, ["infer", "run", "pics"])
    assert result.exit_code == 0, result.output
    assert "共 4 帧" in result.stdout and "分段耗时" in result.stdout
    assert all(stage in result.stdout for stage in ("取帧", "推理", "绘制", "输出"))
    [record] = list_runs(stage="infer")
    config = read_yaml(workspace / record["dir"] / "config.yaml")
    assert config["backend"] == "demo" and config["thresholds"] == {"helmet": 0.5, "head": 0.5}


def test_infer_without_thresholds_explains_what_to_do(workspace, demo_model, labeled_images):
    """模型说明里没有阈值、配置里也没写：退出码 1，提示先选阈值；不留推理运行。"""
    entry = find_model(demo_model.ref)
    entry.card.thresholds = {}
    write_card(entry.dir, entry.card)
    write_config(workspace)
    result = CliRunner().invoke(cli, ["infer", "run", "pics"])
    assert result.exit_code == 1 and "--apply-thresholds" in result.stderr
    assert list_runs(stage="infer") == []


def test_threads_option_switches_to_the_pipeline(workspace, demo_model, labeled_images):
    """--threads 用流水线（不用改配置）：同样 4 帧，给出串行与流水线的估算。"""
    write_config(workspace)
    result = CliRunner().invoke(cli, ["infer", "run", "pics", "--threads"])
    assert result.exit_code == 0, result.output
    assert "流水线，离线，队列上限 4" in result.stdout and "共 4 帧" in result.stdout
    assert "估算：串行每秒约" in result.stdout and "流水线每秒最多约" in result.stdout

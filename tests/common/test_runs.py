"""运行查询：列出、筛选、按引用或编号查找。"""

import json

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.errors import RunNotFoundError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.run import start_run
from pitchside_ads.common.runs import find_run, list_runs


@pytest.fixture
def three_runs(workspace):
    """造三次运行：一次成功的 init、一次成功的 train、一次失败的 train。"""
    refs = []
    with start_run("init") as run:
        refs.append(run.ref)
    with start_run("train", dataset="helmet") as run:
        refs.append(run.ref)
    with pytest.raises(ValueError), start_run("train", dataset="helmet") as run:
        refs.append(run.ref)
        raise ValueError("模拟失败")
    return refs


def test_list_runs_newest_first(three_runs):
    """运行按时间倒序列出，目录写成相对工作区的路径。"""
    runs = list_runs()
    assert [r["ref"] for r in runs] == sorted(
        three_runs, key=lambda ref: ref.split("/")[-1], reverse=True
    )
    assert all(r["dir"].startswith("runs/") for r in runs)


def test_list_runs_filters(three_runs):
    """可以按数据集、阶段、状态筛选。"""
    assert len(list_runs(dataset="helmet")) == 2
    assert len(list_runs(stage="init")) == 1
    assert len(list_runs(status="failed")) == 1
    assert len(list_runs(dataset="_workspace")) == 1


def test_list_runs_empty_workspace(workspace):
    """还没有任何运行：返回空列表。"""
    assert list_runs() == []


def test_list_runs_skips_broken_record(three_runs, workspace):
    """run.json 坏掉的运行被跳过，其余照常列出。"""
    broken = workspace / "runs" / "_workspace" / "init" / "20200101-000000-0000"
    broken.mkdir(parents=True)
    (broken / "run.json").write_text("{坏掉的", encoding="utf-8")
    assert len(list_runs()) == 3  # 坏文件被跳过，其余照常列出


def test_find_run_by_ref_id_and_prefix(three_runs):
    """可以用完整引用、运行编号或编号的前几位找到运行。"""
    ref = three_runs[0]
    run_id = ref.split("/")[-1]
    assert find_run(ref)["ref"] == ref
    assert find_run(run_id)["ref"] == ref
    # 编号前缀：只要唯一就行。三次运行可能在同一秒里创建，前缀要取到与另外两次区分开为止，
    # 否则随机码的前两位碰巧相同时，这条测试会偶尔失败
    others = [r.split("/")[-1] for r in three_runs[1:]]
    prefix = next(
        run_id[:k]
        for k in range(1, len(run_id))
        if not any(o.startswith(run_id[:k]) for o in others)
    )
    assert find_run(prefix)["ref"] == ref


def test_find_run_not_found(three_runs):
    """找不到：报 RunNotFoundError，并给出提示。"""
    with pytest.raises(RunNotFoundError) as info:
        find_run("19990101")
    assert info.value.hint


def test_find_run_ambiguous(three_runs):
    """前缀匹配到多次运行：报错，并说明匹配到几次。"""
    with pytest.raises(RunNotFoundError) as info:
        find_run("helmet/train/")  # 两次 train 都以它开头
    assert "匹配到 2 次运行" in info.value.message


def test_runs_list_command(three_runs):
    """pitchside runs list 输出表格，状态写成中文。"""
    result = CliRunner().invoke(cli, ["runs", "list"])
    assert result.exit_code == 0
    assert "运行引用" in result.output
    assert "失败" in result.output


def test_runs_list_json_is_clean(three_runs):
    """--json 的输出只有 JSON，可以直接被脚本解析（日志不会混进标准输出）。"""
    result = CliRunner().invoke(cli, ["runs", "list", "--json"])
    assert len(json.loads(result.stdout)) == 3


def test_runs_show_command(three_runs):
    """pitchside runs show 显示一次运行的详情。"""
    result = CliRunner().invoke(cli, ["runs", "show", three_runs[0]])
    assert result.exit_code == 0
    assert three_runs[0] in result.output


def test_runs_show_unknown_is_user_error(three_runs):
    """编号不存在：显示错误与提示，退出码 1。"""
    result = CliRunner().invoke(cli, ["runs", "show", "19990101"])
    assert result.exit_code == 1
    assert "错误：找不到运行" in result.stderr


# ---------------------------------------------------------------- D5：覆盖项与 MLflow 编号
def test_run_records_overrides_and_mlflow_run(workspace):
    """run.json 新增 overrides 与 mlflow_run：开始时为空，记录后立即写进文件。"""
    with start_run("train", dataset="helmet") as run:
        info = read_json(run.dir / "run.json")
        assert info["overrides"] == [] and info["mlflow_run"] is None
        run.record_overrides([{"key": "framework.epochs", "from": 100, "to": 3, "source": "--set"}])
        run.set_mlflow_run("4c2e9a1f")
        info = read_json(run.dir / "run.json")
        assert info["overrides"][0]["to"] == 3 and info["mlflow_run"] == "4c2e9a1f"

"""训练器：约定只有 defaults、preflight、train 三个方法；训练器用注册表登记。"""

import importlib.util

import pytest

from pitchside_ads.common.run import start_run
from pitchside_ads.train.metrics import read_metrics
from pitchside_ads.train.recipe import parse_recipe
from pitchside_ads.train.registry import TRAINERS, TrainJob, TrainResult
from pitchside_ads.train.service import PreflightError, plan_training, run_training


def test_trainer_table_runs_fail_fast():
    """训练的每一步前后衔接：训练器表是流水线执行，出错就停。"""
    assert TRAINERS.kind == "训练器" and TRAINERS.mode == "fail_fast"


def test_job_and_result_carry_what_trainers_need(dataset_version):
    """训练器从平台拿到数据集版本、data.yaml、类别表和框架参数；交回权重、指标和模型的基本信息。"""
    job = TrainJob(
        dataset_version, dataset_version.path / "export" / "yolo" / "data.yaml", ("helmet", "head")
    )
    assert job.framework == {} and job.data_yaml.is_file()
    result = TrainResult(dataset_version.path / "best.pt", {"mAP50": 0.5}, "demo")
    assert (result.task, result.imgsz) == ("detect", 640)


# ---------------------------------------------------------------- demo 训练器
def demo_job(dataset_version, **framework):
    return TrainJob(
        dataset_version,
        dataset_version.path / "export" / "yolo" / "data.yaml",
        ("helmet", "head"),
        {**TRAINERS.get("demo")().defaults(), **framework},
    )


def test_demo_preflight_checks_framework_params_like_a_framework(dataset_version):
    """demo 的预检像真实框架一样：参数名写错提示相近的写法；轮数必须是正整数；问题一次全部列出。"""
    problems = TRAINERS.get("demo")().preflight(demo_job(dataset_version, imgsize=320, epochs=0))
    assert len(problems) == 2
    assert "是不是想写 imgsz" in problems[0] and "epochs" in problems[1]
    assert TRAINERS.get("demo")().preflight(demo_job(dataset_version)) == []


def test_demo_produces_the_same_structure_as_real_training(dataset_version, tmp_path):
    """每轮回报一行指标；framework/ 下有权重和结果表；同样的输入产物逐字节相同。"""
    rows = []
    result = TRAINERS.get("demo")().train(
        demo_job(dataset_version, epochs=4), tmp_path / "a", rows.append
    )
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]
    assert result.weights == tmp_path / "a" / "weights" / "best.pt" and result.weights.is_file()
    assert (tmp_path / "a" / "results.csv").is_file() and set(result.metrics) == {
        "precision",
        "recall",
        "mAP50",
        "mAP50-95",
    }
    TRAINERS.get("demo")().train(
        demo_job(dataset_version, epochs=4), tmp_path / "b", lambda row: None
    )
    assert (tmp_path / "a" / "weights" / "best.pt").read_bytes() == (
        tmp_path / "b" / "weights" / "best.pt"
    ).read_bytes()


# ---------------------------------------------------------------- ultralytics 训练器
YOLO_RECIPE = {
    "dataset": "helmet",
    "trainer": {"name": "ultralytics"},
    "framework": {"epochs": 2, "imgsz": 320},
}


def yolo_recipe(**framework):
    data = {**YOLO_RECIPE, "framework": {**YOLO_RECIPE["framework"], **framework}}
    return parse_recipe(data, name="helmet-yolo", where="configs/train/helmet-yolo.yaml")


@pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is not None, reason="这台电脑装了 ultralytics"
)
def test_ultralytics_is_unavailable_without_the_extra(dataset_version):
    """没装 ultralytics：只有这个训练器不可用，预检提示安装方式（SRS IF-PLG-03）。"""
    assert TRAINERS.missing("ultralytics") == ["ultralytics"]
    with pytest.raises(PreflightError) as info:
        plan_training(yolo_recipe())
    assert "uv sync --extra train" in info.value.problems[0]


def test_ultralytics_preflight_lets_the_framework_check_its_params(
    dataset_version, fake_ultralytics
):
    """预检：权重不存在、参数名写错（提示相近的名字）、平台的参数写进了配方，一次列出。"""
    with pytest.raises(PreflightError) as info:
        plan_training(yolo_recipe(imgsize=320, data="x.yaml"))
    problems = info.value.problems
    assert len(problems) == 3
    assert "models/pretrained/yolo11n.pt 不存在" in problems[0]
    assert any("是不是想写 imgsz" in p for p in problems) and any(
        "由平台设置" in p for p in problems
    )


def test_ultralytics_trains_in_the_run_dir_and_maps_metrics(
    dataset_version, fake_ultralytics, workspace
):
    """训练：data.yaml 用副本里的，产物写在运行目录的 framework/ 下；每轮指标换成平台的列名，最终验证不重复记。"""
    (workspace / "models" / "pretrained" / "yolo11n.pt").write_bytes(b"pretrained")
    plan = plan_training(yolo_recipe())
    assert plan.config["framework"]["lr0"] == 0.01  # 框架的默认值也进了实际生效的配置
    with start_run("train", dataset="helmet", config=plan.config) as run:
        result = run_training(plan, run=run)
    args = fake_ultralytics["train"]
    assert args["data"] == str(run.dir / "data" / "data.yaml") and (
        args["project"],
        args["name"],
    ) == (str(run.dir), "framework")
    rows = read_metrics(run.dir / "metrics.csv")
    assert [r["epoch"] for r in rows] == [1.0, 2.0] and rows[1]["mAP50"] == pytest.approx(0.4)
    assert result.weights == run.dir / "framework" / "weights" / "best.pt"
    assert (result.arch, result.imgsz, result.metrics) == (
        "yolo11n",
        320,
        {"mAP50": 0.6, "mAP50-95": 0.3},
    )


@pytest.mark.parametrize("requested,effective", [(4, 2), (4, 4), (-1, 8), (0.7, 8)])
def test_fixed_batch_cannot_silently_shrink(
    dataset_version, fake_ultralytics, workspace, requested, effective
):
    from pitchside_ads.common.errors import ConfigError

    (workspace / "models" / "pretrained" / "yolo11n.pt").write_bytes(b"pretrained")
    fake_ultralytics["effective_batch"] = effective
    plan = plan_training(yolo_recipe(batch=requested))
    if requested == 4 and effective != requested:
        with (
            pytest.raises(ConfigError, match="实际 batch=2"),
            start_run("train", dataset="helmet", config=plan.config) as run,
        ):
            run_training(plan, run=run)
        assert not (run.dir / "metrics.csv").exists()
    else:
        with start_run("train", dataset="helmet", config=plan.config) as run:
            result = run_training(plan, run=run)
        assert result.weights.is_file()

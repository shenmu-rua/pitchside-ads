"""训练流程：预检把问题一次列全；训练记下实际生效的配置、覆盖项和输入；训练不改动数据集版本。"""

import pytest

from pitchside_ads.common.fileio import read_json, read_yaml
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.version import verify_version
from pitchside_ads.models.card import read_card
from pitchside_ads.train.metrics import read_metrics
from pitchside_ads.train.recipe import parse_recipe
from pitchside_ads.train.service import PreflightError, plan_training, run_training

DEMO = {
    "dataset": "helmet",
    "trainer": "demo",
    "framework": {"epochs": 3},
    "tracking": {"mlflow": False},
}


def recipe(**changes):
    return parse_recipe(
        {**DEMO, **changes}, name="helmet-demo", where="configs/train/helmet-demo.yaml"
    )


def train(plan):
    with start_run("train", dataset="helmet", config=plan.config) as run:
        result = run_training(plan, run=run)
    return run, result


def test_plan_locks_the_dataset_and_merges_three_layers(dataset_version):
    """计划里：数据集锁定成完整的版本编号；参数三层合并；覆盖项记下谁改了什么。"""
    plan = plan_training(recipe(), ["framework.epochs=2"])
    assert plan.config["dataset"] == f"helmet@{dataset_version.version}"
    assert plan.config["framework"] == {"epochs": 2, "imgsz": 640, "batch": 16}
    assert [(o.key, o.old, o.new, o.source) for o in plan.overrides] == [
        ("framework.epochs", 3, 2, "--set")
    ]


def test_preflight_lists_every_problem_at_once(dataset_version):
    """预检不在第一个问题处停下：参数名写错、轮数不对，一次全部列出。"""
    with pytest.raises(PreflightError) as info:
        plan_training(recipe(framework={"epochs": 0, "imgsize": 320}))
    assert len(info.value.problems) == 2
    assert "是不是想写 imgsz" in " ".join(info.value.problems)


def test_preflight_reports_a_missing_dataset_version(workspace):
    """数据集还没有版本：作为预检的问题报出来，并给出提示。"""
    with pytest.raises(PreflightError) as info:
        plan_training(recipe())
    assert "helmet" in info.value.problems[0]


def test_training_records_config_overrides_and_inputs(dataset_version):
    """运行目录里：实际生效的完整配置、每轮一行的 metrics.csv；run.json 记下覆盖项和输入。"""
    run, result = train(plan_training(recipe(), ["framework.epochs=2"]))
    assert read_yaml(run.dir / "config.yaml")["framework"]["epochs"] == 2
    assert [row["epoch"] for row in read_metrics(run.dir / "metrics.csv")] == [1.0, 2.0]
    info = read_json(run.dir / "run.json")
    assert info["overrides"] == [{"key": "framework.epochs", "from": 3, "to": 2, "source": "--set"}]
    assert info["inputs"]["dataset"] == f"helmet@{dataset_version.version}"
    assert set(info["inputs"]) == {"dataset", "dataset_fp", "data_run", "recipe_fp"}
    assert info["summary"]["weights"] == "framework/weights/best.pt" and result.weights.is_file()


def test_training_uses_a_copy_and_leaves_the_version_untouched(dataset_version, monkeypatch):
    """训练用导出目录的独立副本：训练框架往数据目录里写缓存，数据集版本照样核对通过。"""
    from pitchside_ads.train.registry import TRAINERS

    demo = TRAINERS.get("demo")
    real_train = demo.train

    def writes_a_cache(self, job, out, on_epoch):
        (job.data_yaml.parent / "train" / "labels" / "img_00.cache").write_text(
            "缓存", encoding="utf-8"
        )
        (job.data_yaml.parent / "train" / "labels" / "img_00.txt").write_text("", encoding="utf8")
        return real_train(self, job, out, on_epoch)

    monkeypatch.setattr(demo, "train", writes_a_cache)
    run, _ = train(plan_training(recipe()))
    assert (run.dir / "data" / "train" / "labels" / "img_00.cache").is_file()
    assert verify_version(dataset_version, deep=True) == []


def test_successful_training_writes_the_model_card(dataset_version):
    """成功的训练写模型说明：身份就是运行引用；权重留在运行目录，记下路径和 md5。"""
    run, result = train(plan_training(recipe()))
    card = read_card(run.dir)
    assert card.ref == run.ref and card.display_name.startswith("helmet-demo-n-")
    assert card.dataset == f"helmet@{dataset_version.version}" and card.classes == [
        "helmet",
        "head",
    ]
    assert card.weights == {
        "best": "framework/weights/best.pt",
        "md5": hash_file(result.weights, "md5"),
    }
    assert card.metrics == result.metrics
    assert card.predictor == "demo"  # 训练器声明的预测器（D6）


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("per_recipe", [False, True])
def test_temporary_training_copy_is_isolated_no_test_and_local_cleanup(
    dataset_version, monkeypatch, fail, per_recipe
):
    from pitchside_ads.common.fingerprint import fingerprint_folder
    from pitchside_ads.train.registry import TRAINERS

    plan = plan_training(recipe())
    original = plan.job.data_yaml.parent
    expected = {part: fingerprint_folder(original / part) for part in ("train", "val")}
    before = hash_file(plan.job.data_yaml)
    demo = TRAINERS.get("demo")
    run_original = demo.train
    seen = []

    def isolated(self, job, out, on_epoch):
        temp = job.data_yaml.parent
        seen.append(temp)
        assert temp.parent == out.parent
        assert {f.name for f in temp.iterdir()} == {"train", "val", job.data_yaml.name}
        assert not (temp / "test").exists()
        assert hash_file(job.data_yaml) == before
        assert {p: fingerprint_folder(temp / p) for p in expected} == expected
        train_label = temp / "train" / "labels" / "img_00.txt"
        assert not train_label.samefile(original / "train" / "labels" / "img_00.txt")
        train_label.write_text("mutated", encoding="utf-8")
        if fail:
            raise RuntimeError("interrupted")
        return run_original(self, job, out, on_epoch)

    if per_recipe:
        monkeypatch.setattr(plan.trainer, "temporary_train_val", True, raising=False)
    else:
        monkeypatch.setitem(TRAINERS.entry("demo").meta, "temporary_train_val", True)
    monkeypatch.setattr(demo, "train", isolated)
    if fail:
        with pytest.raises(RuntimeError, match="interrupted"):
            train(plan)
    else:
        run, result = train(plan)
        assert result.weights.is_file() and (run.dir / "metrics.csv").is_file()
        assert read_json(run.dir / "run.json")["summary"]["training_copy"] == {
            "temporary": True,
            "parts": expected,
            "yaml_sha256": before,
        }
    assert len(seen) == 1 and not seen[0].exists()
    assert verify_version(dataset_version, deep=True) == []
    assert TRAINERS.entry("board-union").meta["temporary_train_val"] is True


def test_logo_temp_copy_does_not_change_other_yolo_recipes():
    from pitchside_ads.train.registry import TRAINERS

    trainer = TRAINERS.get("ultralytics")
    assert trainer(optimizer_trace=True).temporary_train_val is True
    assert trainer().temporary_train_val is False

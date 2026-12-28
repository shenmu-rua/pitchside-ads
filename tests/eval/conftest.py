"""评估模块测试的夹具：一个用 demo 训练器训练出的模型；另一个数据集版本。"""

import pytest

from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.export import TRAIN_FORMAT, export_training
from pitchside_ads.data.core.version import write_version
from pitchside_ads.models.catalog import find_model
from pitchside_ads.train.recipe import parse_recipe
from pitchside_ads.train.service import plan_training, run_training


@pytest.fixture
def trained_model(dataset_version):
    """在 dataset_version 上用 demo 训练器训练 2 轮，返回模型（ModelEntry）。"""
    data = {
        "dataset": "helmet",
        "trainer": "demo",
        "framework": {"epochs": 2},
        "tracking": {"mlflow": False},
    }
    plan = plan_training(
        parse_recipe(data, name="helmet-demo", where="configs/train/helmet-demo.yaml")
    )
    with start_run("train", dataset="helmet", config=plan.config) as run:
        run_training(plan, run=run)
    return find_model(run.ref)


@pytest.fixture
def other_version(workspace, dataset_version):
    """用同样的图片和划分，再写一个数据集版本；可以指定类别表。用法：other_version(("head", "helmet"))。"""

    def make(classes=("helmet", "head")):
        samples, split = dataset_version.samples(), dataset_version.split()
        images = workspace / "demo_images"

        def build_export(out):
            export_training(
                samples, split, out / TRAIN_FORMAT, classes=tuple(classes), images=images
            )

        info = {
            "settings": {"classes": list(classes)},
            "fingerprints": {"raw": fingerprint_of("raw")},
            "export": {"format": TRAIN_FORMAT, "data_yaml": f"export/{TRAIN_FORMAT}/data.yaml"},
        }
        version, _ = write_version(
            "helmet",
            fingerprint_of(["other", *classes]),
            samples=samples,
            split=split,
            info=info,
            build_export=build_export,
        )
        return version

    return make

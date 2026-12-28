"""训练配方：四段，平台只校验自己负责的三段；数据集运行时锁定成具体的版本。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.version import VersionNotFoundError
from pitchside_ads.train.recipe import DatasetRef, load_recipe, parse_recipe, resolve_dataset

GOOD = {
    "dataset": "helmet@latest",
    "trainer": {"name": "demo", "params": {"seed": 1}},
    "framework": {"epochs": 3, "imgsz": 320, "anything_the_framework_knows": True},
    "tracking": {"mlflow": False},
}


def parse(**changes):
    return parse_recipe(
        {**GOOD, **changes}, name="helmet-demo", where="configs/train/helmet-demo.yaml"
    )


def test_recipe_has_four_sections_and_framework_is_untouched():
    """framework 段原样保存：平台不认识、也不校验里面的参数。"""
    recipe = parse()
    assert (recipe.trainer, recipe.trainer_params, recipe.mlflow) == ("demo", {"seed": 1}, False)
    assert recipe.framework == {"epochs": 3, "imgsz": 320, "anything_the_framework_knows": True}
    assert recipe.to_dict()["tracking"] == {
        "mlflow": False,
        "experiment": "helmet",
    }  # 实验名默认用数据集名


def test_platform_sections_are_checked():
    """平台负责的段写错：报出文件和位置，提示相近的写法。"""
    with pytest.raises(ConfigError) as info:
        parse_recipe({**GOOD, "framwork": {}}, name="x", where="configs/train/x.yaml")
    assert "是不是想写 framework" in info.value.hint
    with pytest.raises(ConfigError, match=r"tracking\.mlflow"):
        parse(tracking={"mlflow": "yes"})
    with pytest.raises(ConfigError, match="trainer"):
        parse(trainer={"params": {}})
    assert parse(trainer="demo").trainer == "demo"  # 只写名字的简写


@pytest.mark.parametrize(
    ("text", "expected"),
    [("helmet", DatasetRef("helmet", "latest")), ("helmet@3f9a1c", DatasetRef("helmet", "3f9a1c"))],
)
def test_dataset_ref(text, expected):
    """数据集写成“名称”“名称@latest”或“名称@版本编号”。"""
    assert DatasetRef.parse(text, where="x") == expected
    assert str(expected) in ("helmet@latest", "helmet@3f9a1c")


def test_dataset_is_locked_to_a_version(dataset_version):
    """latest 与编号的前几位都锁定成同一个完整的版本；找不到时报错。"""
    assert resolve_dataset(DatasetRef("helmet")).version == dataset_version.version
    assert (
        resolve_dataset(DatasetRef("helmet", dataset_version.version[:5])).version
        == dataset_version.version
    )
    with pytest.raises(VersionNotFoundError):
        resolve_dataset(DatasetRef("helmet", "ffffff"))
    with pytest.raises(VersionNotFoundError):
        resolve_dataset(DatasetRef("unknown"))


def test_load_recipe_lists_existing_ones(workspace, write_recipe):
    """配方文件不存在时，列出已有的配方。"""
    write_recipe("helmet-demo", "dataset: helmet\ntrainer: demo\n")
    assert load_recipe("helmet-demo").trainer == "demo"
    with pytest.raises(ConfigError) as info:
        load_recipe("helmet-yolo")
    assert "helmet-demo" in info.value.hint

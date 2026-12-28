"""三层参数合并：框架默认值 → 配方 → --set；每一处改动都记成覆盖项。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.train.overrides import apply_set, merge, parse_set

DEFAULTS = {"epochs": 100, "imgsz": 640, "batch": 16}
RECIPE = {
    "dataset": "helmet@latest",
    "trainer": {"name": "demo", "params": {}},
    "framework": {"epochs": 100, "imgsz": 320},
    "tracking": {"mlflow": True, "experiment": "helmet"},
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("framework.epochs=3", ("framework.epochs", 3)),
        ("framework.lr0=0.005", ("framework.lr0", 0.005)),
        ("tracking.mlflow=false", ("tracking.mlflow", False)),
        ("dataset=helmet@3f9a1c", ("dataset", "helmet@3f9a1c")),
        ("framework.classes=[0, 1]", ("framework.classes", [0, 1])),
    ],
)
def test_set_values_are_parsed_like_yaml(text, expected):
    """--set 的值按 YAML 解析：整数、小数、布尔、列表、文字。"""
    assert parse_set(text) == expected


def test_set_must_have_an_equals_sign():
    """--set 没有等号：报错并给出写法。"""
    with pytest.raises(ConfigError, match="键=值"):
        parse_set("framework.epochs")


def test_merge_layers_and_records_who_changed_what():
    """框架默认值 → 配方 → --set：最终值取最后一层；配方改动的、--set 改动的都记下来，与默认值相同的不记。"""
    config, overrides = merge(DEFAULTS, RECIPE, ["framework.epochs=3"])
    assert config["framework"] == {"epochs": 3, "imgsz": 320, "batch": 16}
    assert [o.to_dict() for o in overrides] == [
        {"key": "framework.imgsz", "from": 640, "to": 320, "source": "配方"},
        {"key": "framework.epochs", "from": 100, "to": 3, "source": "--set"},
    ]
    assert RECIPE["framework"]["epochs"] == 100  # 原来的配方不被修改


def test_set_can_add_new_keys_and_nested_paths():
    """--set 可以写配方里原本没有的键（原值记为 None），中间缺的层自动补上。"""
    config = {"framework": {}}
    override = apply_set(config, "framework.augment.hsv_h", 0.02)
    assert config == {"framework": {"augment": {"hsv_h": 0.02}}}
    assert override.to_dict() == {
        "key": "framework.augment.hsv_h",
        "from": None,
        "to": 0.02,
        "source": "--set",
    }


def test_set_section_typo_suggests():
    """第一段不是配方的四段之一：提示相近的名字。"""
    with pytest.raises(ConfigError) as info:
        apply_set({}, "framwork.epochs", 3)
    assert "是不是想写 framework" in info.value.hint

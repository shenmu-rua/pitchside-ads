"""数据集配置：人写的文件，程序只读；错误信息带“文件 › 字段”的位置和改法。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.config import load_dataset_config, parse_dataset_config

GOOD = """\
name: helmet
source:
  format: voc
  dir: helmet
classes: [helmet, head]
display_names: {helmet: 已戴安全帽}
"""


def parse(**changes):
    """在一份正确的配置上改几项再校验。"""
    data = {
        "name": "helmet",
        "source": {"format": "voc", "dir": "helmet"},
        "classes": ["helmet", "head"],
    }
    data.update(changes)
    return parse_dataset_config(data, name="helmet", where="configs/datasets/helmet.yaml")


def test_load_a_valid_config(write_config):
    """正确的配置读成 DatasetConfig；missing_label 默认是 unlabeled。"""
    write_config("helmet", GOOD)
    cfg = load_dataset_config("helmet")
    assert cfg.classes == ("helmet", "head")
    assert (cfg.source.format, cfg.source.dir, cfg.source.missing_label) == (
        "voc",
        "helmet",
        "unlabeled",
    )
    assert cfg.display_names == {"helmet": "已戴安全帽"}


def test_missing_file_says_where(workspace):
    """配置文件不存在：说明应该在哪里，并给出提示。"""
    with pytest.raises(ConfigError) as info:
        load_dataset_config("helmet")
    assert "configs/datasets/helmet.yaml" in info.value.message
    assert info.value.hint


def test_unknown_key_suggests_the_right_one():
    """拼错的字段名：报出“文件 › 字段”，并提示最相近的正确写法。"""
    with pytest.raises(ConfigError) as info:
        parse(clases=["helmet"])
    assert info.value.message.startswith("configs/datasets/helmet.yaml › clases：")
    assert "是不是想写 classes" in info.value.hint


def test_unknown_source_key_suggests_the_right_one():
    """source 段里的字段名也一样检查。"""
    with pytest.raises(ConfigError) as info:
        parse(source={"fromat": "voc", "dir": "helmet"})
    assert "source.fromat" in info.value.message
    assert "是不是想写 format" in info.value.hint


def test_name_must_match_file():
    """name 必须与文件名一致。"""
    with pytest.raises(ConfigError, match="不一致"):
        parse(name="hat")


def test_missing_label_must_be_known():
    """missing_label 只能是 unlabeled 或 no_objects，写错时提示相近的值。"""
    with pytest.raises(ConfigError) as info:
        parse(source={"format": "voc", "dir": "helmet", "missing_label": "no_object"})
    assert "是不是想写 no_objects" in info.value.hint


@pytest.mark.parametrize("classes", [[], ["helmet", "helmet"], ["helmet", 3], "helmet"])
def test_classes_must_be_a_list_of_unique_names(classes):
    """类别表必须是非空的列表，类别名是非空的文字且不重复。"""
    with pytest.raises(ConfigError):
        parse(classes=classes)


def test_display_names_must_refer_to_classes():
    """显示名只能给类别表里的类别。"""
    with pytest.raises(ConfigError, match="类别表里没有"):
        parse(display_names={"person": "人"})


def test_task_is_optional_and_checked():
    """不写 task 就是检测；写错时提示最相近的写法。"""
    data = {"name": "d", "source": {"format": "yolo", "dir": "d"}, "classes": ["a"]}
    assert parse_dataset_config(data, name="d", where="d.yaml").task == "detect"
    with pytest.raises(ConfigError) as info:
        parse_dataset_config({**data, "task": "segmnt"}, name="d", where="d.yaml")
    assert "segment" in info.value.hint


# ---------------------------------------------------------------- D3：split 段
def test_split_section_defaults():
    """不写 split 段：hash 划分，参数用默认值，小类告警阈值为 5。"""
    cfg = parse()
    assert (cfg.split.method, cfg.split.params, cfg.split.min_per_class) == ("hash", {}, 5)
    assert cfg.where == "configs/datasets/helmet.yaml"


def test_split_section_is_checked():
    """split 段里的字段名写错、阈值不是非负整数：报错并提示。"""
    with pytest.raises(ConfigError) as info:
        parse(split={"methd": "group"})
    assert "是不是想写 method" in info.value.hint
    with pytest.raises(ConfigError, match="min_per_class"):
        parse(split={"min_per_class": -1})


def test_freeze_from_must_be_a_version_id():
    """freeze_from 写的是版本编号；写成数字或空字符串时报错。"""
    assert parse(split={"freeze_from": "3f9a1c"}).split.freeze_from == "3f9a1c"
    with pytest.raises(ConfigError, match="freeze_from"):
        parse(split={"freeze_from": 123})


# ---------------------------------------------------------------- D4：checks 与 clean 段
def test_checks_and_clean_default_to_nothing_special():
    """不写 checks：为 None，表示全部启用；不写 clean：一律不清洗。"""
    cfg = parse()
    assert cfg.checks is None and cfg.clean == {}


def test_checks_and_clean_are_read():
    """checks 原样保存，由质检子包按注册表检查；clean 读成“动作 → 问题代码”。"""
    cfg = parse(
        checks={"boxes": {"params": {"min_size": 3}}, "labels": None},
        clean={"clip_box": ["out_of_bounds"]},
    )
    assert cfg.checks == {"boxes": {"params": {"min_size": 3}}, "labels": {}}
    assert cfg.clean == {"clip_box": ("out_of_bounds",)}


def test_clean_section_is_checked():
    """clean 段的动作名写错、问题代码不是列表：报错并提示。"""
    with pytest.raises(ConfigError) as info:
        parse(clean={"drop_samples": ["unreadable"]})
    assert "是不是想写 drop_sample" in info.value.hint
    with pytest.raises(ConfigError, match=r"clean\.clip_box"):
        parse(clean={"clip_box": "out_of_bounds"})

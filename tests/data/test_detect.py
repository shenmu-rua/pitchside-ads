"""只检测一部分类别（detect）：不写就是全部；写了，后面的每一步都只看见要检测的类别。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.service import drop_ignored
from pitchside_ads.data.core.config import load_dataset_config, parse_dataset_config
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.pipeline import QualityError, prepare

RAW = "name: helmet\nsource: {format: voc, dir: helmet}\n"


def parse(**extra):
    """三个类别的配置，加上 extra 里的字段。"""
    data = {
        "name": "site",
        "source": {"format": "yolo", "dir": "site"},
        "classes": ["helmet", "head", "vest"],
    }
    return parse_dataset_config({**data, **extra}, name="site", where="site.yaml")


def run_prepare():
    """在一次运行里执行 prepare，返回数据集版本。"""
    with start_run("data", dataset="helmet") as run:
        return prepare(load_dataset_config("helmet"), run=run).version


def test_without_detect_all_classes_are_used():
    """不写 detect：检测全部类别。"""
    cfg = parse()
    assert cfg.classes == ("helmet", "head", "vest")
    assert cfg.ignored == ()


def test_detect_decides_the_classes_and_their_order():
    """写了 detect：类别编号按 detect 的顺序；其余的记进 ignored；用不到的显示名一起去掉。"""
    cfg = parse(detect=["vest", "helmet"], display_names={"head": "人头", "vest": "背心"})
    assert cfg.classes == ("vest", "helmet")
    assert cfg.ignored == ("head",)
    assert cfg.display_names == {"vest": "背心"}


@pytest.mark.parametrize("bad", [[], "head", ["head", "head"], ["haed"]])
def test_a_wrong_detect_is_reported(bad):
    """空列表、不是列表、重复、写错名字都报错：空列表不能当成“全部”。"""
    with pytest.raises(ConfigError, match="detect"):
        parse(detect=bad)


def test_a_misspelled_name_gets_a_short_hint():
    """写错名字时提示相近的写法；类别很多时只列前几个，不刷屏。"""
    names = [f"thing{i:02d}" for i in range(80)] + ["helmet"]
    with pytest.raises(ConfigError) as caught:
        parse(classes=names, detect=["helmt"])
    assert "是不是想写 helmet？" in caught.value.hint
    assert "共 81 个" in caught.value.hint
    assert "thing50" not in caught.value.hint


def test_an_image_without_wanted_objects_is_a_negative_sample():
    """去掉不检测的类别之后一个目标都不剩：是“无目标”。未标注的图还是未标注，不能当负样本。"""
    box = Box(0, 0, 8, 8)
    only_head = Sample("a.jpg", 32, 24, "labeled", (Obj("head", box),))
    both = Sample("b.jpg", 32, 24, "labeled", (Obj("head", box), Obj("helmet", box)))
    unlabeled = Sample("c.jpg", 32, 24, "unlabeled", ())
    assert drop_ignored(only_head, ("head",)).status == "no_objects"
    assert drop_ignored(both, ("head",)).objects == (Obj("helmet", box),)
    assert drop_ignored(unlabeled, ("head",)) == unlabeled
    assert drop_ignored(both, ()) is both


def test_prepare_only_sees_the_wanted_classes(workspace, raw_helmet, write_config):
    """版本里只有要检测的类别：计数、data.yaml、处理设置都一致；处理指纹和检测全部时不同。"""
    everything = run_prepare()
    write_config("helmet", RAW + "classes: [helmet, head]\ndetect: [head]\n")
    version = run_prepare()
    data_yaml = read_yaml(version.path / version.info["export"]["data_yaml"])
    assert data_yaml["names"] == ["head"] and data_yaml["nc"] == 1
    assert list(version.info["counts"]["train"]["objects"]) == ["head"]
    assert version.info["settings"]["ignored"] == ["helmet"]
    assert "ignored" not in everything.info["settings"]
    assert version.version != everything.version


def test_missing_classes_point_to_detect(workspace, raw_helmet, write_config):
    """类别太多、有的份里缺某一类：清洗处理不了，提示用 detect 只检测需要的几类。"""
    write_config("helmet", RAW + "classes: [helmet, head, vest]\n")
    with pytest.raises(QualityError) as caught:
        run_prepare()
    assert "detect" in caught.value.hint


def test_a_class_missing_from_the_table_is_still_an_error(workspace, raw_helmet, write_config):
    """标注里的类别既不在 classes 也不在 detect 里：多半是拼错了，照样拦下，不会被悄悄丢掉。"""
    write_config("helmet", RAW + "classes: [head, vest]\ndetect: [head]\n")
    with pytest.raises(QualityError):
        run_prepare()

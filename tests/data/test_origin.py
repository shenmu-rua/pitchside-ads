"""数据自带的来历：下载时就分好的 train、valid、test，和 Roboflow 同一张原图的几个增强版本。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.config import parse_dataset_config
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.core.origin import original_name, own_split, source_part
from pitchside_ads.data.split.registry import SPLITTERS
from pitchside_ads.data.split.service import split_samples


def samples(*ids):
    """只有身份不同的样本。"""
    return [Sample(i, 64, 48, "labeled", (Obj("helmet", Box(1, 1, 20, 20)),)) for i in ids]


@pytest.mark.parametrize(
    ("sample_id", "part"),
    [
        ("train/a.jpg", "train"),
        ("valid/a.jpg", "val"),
        ("helmet-v3/test/a.jpg", "test"),  # 外面多套一层也认
        ("train2017/a.jpg", "train"),  # COCO 官方的目录名
        ("Validation/a.jpg", "val"),
        ("site01/a.jpg", None),
        ("testing-area/a.jpg", None),  # 只认整个目录名
        ("train.jpg", None),  # 文件名不算
    ],
)
def test_source_part_reads_the_folder_names(sample_id, part):
    """从身份的目录里认出原来属于哪一份；认不出就说认不出。"""
    assert source_part(sample_id) == part


def test_own_split_needs_every_image_and_more_than_one_part():
    """每张图都认得出、并且不止一份，才算自带划分。"""
    assert own_split(["train/a.jpg", "train/b.jpg", "valid/a.jpg"]) == {"train": 2, "val": 1}
    assert own_split(["train/a.jpg", "valid/a.jpg", "c.jpg"]) == {}
    assert own_split(["train/a.jpg", "train/b.jpg"]) == {}


def test_preset_keeps_every_image_where_it_was():
    """沿用自带的划分：一张都不换份。"""
    split = SPLITTERS.get("preset")(samples("train/a.jpg", "valid/a.jpg", "test/a.jpg"))
    assert split == {"train/a.jpg": "train", "valid/a.jpg": "val", "test/a.jpg": "test"}


def test_preset_does_not_guess():
    """有一张看不出原来属于哪一份：报错，说清是哪一张。"""
    with pytest.raises(ConfigError, match=r"1 个样本看不出.*c\.jpg"):
        SPLITTERS.get("preset")(samples("train/a.jpg", "c.jpg"))


def test_versions_of_one_original_stay_together():
    """同一张原图的几个增强版本，不管原来在哪个目录，都分进同一份。"""
    ids = [f"{p}/cam_{i}_jpg.rf.{p}{i}.jpg" for i in range(40) for p in ("train", "valid", "test")]
    split = SPLITTERS.get("group")(samples(*ids), group_by="roboflow")
    parts = {}
    for sample_id, part in split.items():
        parts.setdefault(original_name(sample_id), set()).add(part)
    assert len(parts) == 40 and all(len(p) == 1 for p in parts.values())
    assert original_name("site01/cam1_0001.jpg") is None


def config(split=None):
    """一份最小的数据集配置，只有 split 段不同。"""
    data = {"name": "rf", "source": {"format": "yolo", "dir": "rf"}, "classes": ["helmet"]}
    if split:
        data["split"] = split
    return parse_dataset_config(data, name="rf", where="rf.yaml")


def test_breaking_the_original_split_is_reported():
    """自带划分却没有沿用：告警，说清原来测试集里有几张进了训练集；沿用时不告警。"""
    sizes = {"train": 60, "valid": 20, "test": 20}
    data = samples(*(f"{part}/{i}.jpg" for part, n in sizes.items() for i in range(n)))
    result = split_samples(config(), data)
    leaked = sum(p == "train" for i, p in result.split.assignment.items() if i.startswith("test/"))
    assert leaked > 0 and f"原来 test 里的 20 张有 {leaked} 张进了 train" in result.warnings[0]
    assert "method: preset" in result.warnings[0]
    kept = split_samples(config({"method": "preset"}), data)
    assert [kept.counts[p]["images"] for p in ("train", "val", "test")] == [60, 20, 20]
    assert not any("自带划分" in w for w in kept.warnings)


def test_torn_versions_are_reported():
    """同一张原图的几个版本被分进了不同的份：告警；按原图分组后不再告警。"""
    data = samples(*(f"cam_{i}_jpg.rf.{v}{i}.jpg" for i in range(40) for v in "abc"))
    assert any("增强版本被分进了不同的份" in w for w in split_samples(config(), data).warnings)
    grouped = config({"method": "group", "params": {"group_by": "roboflow"}})
    assert not any("增强版本" in w for w in split_samples(grouped, data).warnings)

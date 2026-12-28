"""限制背景图（split.max_background）：只去掉 train 里多出来的无目标图片，val、test 保持真实分布。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.config import load_dataset_config, parse_dataset_config
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.core.version import verify_version
from pitchside_ads.data.pipeline import prepare
from pitchside_ads.data.split.service import split_samples


def config(**split):
    """只有一个类别的配置，split 段取给出的字段。"""
    data = {"name": "site", "source": {"format": "voc", "dir": "site"}, "classes": ["head"]}
    return parse_dataset_config({**data, "split": split}, name="site", where="site.yaml")


@pytest.fixture
def mostly_empty():
    """200 张图，160 张没有目标：从几十个类别里只挑几个来检测时，常常就是这样。"""
    head = Obj("head", Box(0, 0, 8, 8))
    empty = [Sample(f"empty/{i:03d}.jpg", 32, 24, "no_objects", ()) for i in range(160)]
    return empty + [Sample(f"full/{i:03d}.jpg", 32, 24, "labeled", (head,)) for i in range(40)]


def share(samples, result):
    """train 里无目标的图片占多大比例。"""
    train = [s for s in samples if result.split.assignment.get(s.id) == "train"]
    return sum(s.status == "no_objects" for s in train) / len(train)


def test_only_train_is_limited(mostly_empty):
    """train 里的背景图压到上限以内，有目标的图一张不少；val、test 和不限制时完全一样。"""
    free = split_samples(config(), mostly_empty)
    limited = split_samples(config(max_background=0.2), mostly_empty)
    assert share(mostly_empty, free) > 0.7
    assert 0.15 < share(mostly_empty, limited) <= 0.2
    for part in ("val", "test"):
        assert limited.split.ids(part) == free.split.ids(part)
    assert set(free.split.ids("train")) - set(limited.split.ids("train")) == set(limited.dropped)
    assert all(i.startswith("empty/") for i in limited.dropped)


def test_the_same_images_are_kept_every_time(mostly_empty):
    """留下哪些只取决于样本身份：样本顺序反过来，结果一样。"""
    cfg = config(max_background=0.2)
    again = split_samples(cfg, mostly_empty[::-1])
    assert split_samples(cfg, mostly_empty).dropped == again.dropped


def test_zero_keeps_no_background_and_a_loose_limit_keeps_all(mostly_empty):
    """上限为 0：train 里一张背景图都不留。本来就没有超过上限：一张都不去掉。"""
    assert share(mostly_empty, split_samples(config(max_background=0), mostly_empty)) == 0
    assert split_samples(config(max_background=0.95), mostly_empty).dropped == ()


def test_too_much_background_is_reported(mostly_empty):
    """大半是背景图又没有设上限：提醒，并写明怎么限制。设了上限就不再提醒。"""
    warnings = " ".join(split_samples(config(), mostly_empty).warnings)
    assert "没有目标" in warnings and "max_background" in warnings
    limited = split_samples(config(max_background=0.2), mostly_empty)
    assert "max_background" not in " ".join(limited.warnings)


@pytest.mark.parametrize("bad", [1, -0.1, "0.2", True])
def test_a_wrong_limit_is_reported(bad):
    """上限必须是 0～1 之间的数，不含 1。"""
    with pytest.raises(ConfigError, match="max_background"):
        config(max_background=bad)


def test_the_version_leaves_dropped_images_out(workspace, make_image, write_config):
    """去掉的样本不进版本：样本清单、划分、导出对得上，去掉几张写进 dataset.json。"""
    images = workspace / "demo_images"
    samples = []
    for i in range(60):
        sample_id = f"cam1_{i:04d}.jpg"
        make_image(images / sample_id, size=(64, 24), rect=(i, 0, i + 4, 4))  # 每张内容都不同
        name = "head" if i % 3 == 0 else "helmet"  # 只检测 head 时，三分之二的图没有目标
        samples.append(Sample(sample_id, 64, 24, "labeled", (Obj(name, Box(2, 2, 12, 12)),)))
    WRITERS.get("voc")(
        samples, workspace / "data" / "raw" / "helmet", classes=("helmet", "head"), images=images
    )
    text = "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
    write_config(
        "helmet", text + "detect: [head]\nsplit: {method: stratified, max_background: 0.2}\n"
    )
    with start_run("data", dataset="helmet") as run:
        version = prepare(load_dataset_config("helmet"), run=run).version
    dropped = version.info["split"]["dropped_background"]
    assert dropped > 0 and len(version.samples()) == len(samples) - dropped
    assert {s.id for s in version.samples()} == set(version.split().assignment)
    assert verify_version(version, deep=True) == []

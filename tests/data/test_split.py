"""划分方法：稳定、比例、参数校验。hash 划分在新增数据时不改变老样本的去向。"""

from collections import Counter

import pytest

from pitchside_ads.common.errors import ConfigError, NotRegisteredError
from pitchside_ads.data.core.config import parse_dataset_config
from pitchside_ads.data.split.registry import SPLITTERS
from pitchside_ads.data.split.service import small_class_warnings, split_samples


def changed(before: dict, after: dict) -> int:
    """前后两次划分里，同一个样本换了份的数量。"""
    return sum(before[i] != after[i] for i in before)


# ---------------------------------------------------------------- hash
def test_hash_split_is_stable_when_data_grows(many_samples):
    """新增 10% 的样本后重新划分：老样本换划分的数量为 0（SRS NFR-REPRO-02）。"""
    old = SPLITTERS.get("hash")(many_samples(200))
    new = SPLITTERS.get("hash")(many_samples(220))
    assert changed(old, new) == 0


def test_hash_split_ignores_order(many_samples):
    """样本的先后顺序不影响结果。"""
    samples = many_samples(100)
    assert SPLITTERS.get("hash")(samples) == SPLITTERS.get("hash")(list(reversed(samples)))


def test_hash_split_ratios_are_approximate(many_samples):
    """比例是近似的：样本足够多时，三份的实际比例接近设定的比例。"""
    counts = Counter(SPLITTERS.get("hash")(many_samples(4000), ratios=(0.7, 0.2, 0.1)).values())
    assert abs(counts["train"] / 4000 - 0.7) < 0.03
    assert abs(counts["val"] / 4000 - 0.2) < 0.03


def test_salt_gives_another_stable_split(many_samples):
    """换一个 salt，就是另一种同样稳定的划分。"""
    samples = many_samples(200)
    assert SPLITTERS.get("hash")(samples, salt="b") != SPLITTERS.get("hash")(samples)
    assert SPLITTERS.get("hash")(samples, salt="b") == SPLITTERS.get("hash")(samples, salt="b")


@pytest.mark.parametrize("ratios", [(0.8, 0.1, 0.2), (0.0, 0.5, 0.5), (1.1, -0.1, 0.0)])
def test_ratios_must_be_valid(many_samples, ratios):
    """比例必须都不小于 0、加起来等于 1、训练集不为 0。"""
    with pytest.raises(ConfigError, match="划分比例"):
        SPLITTERS.get("hash")(many_samples(10), ratios=ratios)


def test_hash_is_the_default_method():
    """hash 是登记在表里的方法，参数从签名里来。"""
    assert "hash" in SPLITTERS
    assert SPLITTERS.template("hash") == {"ratios": (0.8, 0.1, 0.1), "salt": ""}


# ---------------------------------------------------------------- random
def test_random_split_has_exact_counts(many_samples):
    """random 划分的比例是精确的：100 个样本按 0.8/0.1/0.1 正好是 80/10/10。"""
    counts = Counter(SPLITTERS.get("random")(many_samples(100)).values())
    assert counts == {"train": 80, "val": 10, "test": 10}


def test_random_split_is_reproducible_with_the_same_seed(many_samples):
    """同样的输入、同样的种子，划分相同；换个种子就不同。"""
    samples = many_samples(100)
    assert SPLITTERS.get("random")(samples, seed=1) == SPLITTERS.get("random")(
        list(reversed(samples)), seed=1
    )
    assert SPLITTERS.get("random")(samples, seed=2) != SPLITTERS.get("random")(samples, seed=1)


def test_random_split_moves_old_samples_when_data_grows(many_samples):
    """固定种子也没用：新增 10% 的样本后，大量老样本换了划分。这正是默认用 hash 的原因。"""
    old = SPLITTERS.get("random")(many_samples(200))
    new = SPLITTERS.get("random")(many_samples(220))
    assert changed(old, new) > 40


# ---------------------------------------------------------------- group
def groups_per_part(assignment: dict, key) -> dict:
    """每个组出现在哪几份里。"""
    seen: dict = {}
    for sample_id, part in assignment.items():
        seen.setdefault(key(sample_id), set()).add(part)
    return seen


def test_group_keeps_each_group_in_one_part(many_samples):
    """默认按上一级目录分组：同一个工地的样本全部在同一份。"""
    assignment = SPLITTERS.get("group")(many_samples(200))
    seen = groups_per_part(assignment, lambda i: i.split("/")[0])
    assert all(len(parts) == 1 for parts in seen.values())


def test_group_by_regex(many_samples):
    """用正则表达式取组名：按相机分组，同一台相机的样本在同一份。"""
    assignment = SPLITTERS.get("group")(
        many_samples(200), group_by="regex", pattern=r"^(site\d+/cam\d+)_"
    )
    seen = groups_per_part(assignment, lambda i: i.split("_")[0])
    assert len(seen) == 8 and all(len(parts) == 1 for parts in seen.values())


def test_group_split_is_stable_when_data_grows(many_samples):
    """组的去向由组名决定：新增数据不改变已有样本的去向。"""
    assert (
        changed(
            SPLITTERS.get("group")(many_samples(200)), SPLITTERS.get("group")(many_samples(220))
        )
        == 0
    )


def test_group_regex_needs_a_pattern_that_matches(many_samples):
    """regex 模式没写 pattern、或者有样本匹配不上：报错并给出写法。"""
    with pytest.raises(ConfigError, match="必须写 pattern"):
        SPLITTERS.get("group")(many_samples(10), group_by="regex")
    with pytest.raises(ConfigError, match="匹配不上"):
        SPLITTERS.get("group")(many_samples(10), group_by="regex", pattern=r"^(zone\d+)/")


# ---------------------------------------------------------------- stratified
def heads_per_part(samples, assignment) -> Counter:
    """每一份里含 head 的样本数。"""
    return Counter(assignment[s.id] for s in samples if any(o.cls == "head" for o in s.objects))


def test_stratified_spreads_the_small_class_evenly(many_samples):
    """小类 head 按比例分到每一份：每份里含 head 的样本数与期望值最多差 1。"""
    samples = many_samples(300)
    heads = heads_per_part(samples, SPLITTERS.get("stratified")(samples))
    total = sum(heads.values())
    for part, rate in zip(("train", "val", "test"), (0.8, 0.1, 0.1), strict=True):
        assert abs(heads[part] - total * rate) <= 1


def test_stratified_keeps_overall_ratios(many_samples):
    """总体的样本数也接近设定的比例。"""
    counts = Counter(SPLITTERS.get("stratified")(many_samples(300)).values())
    assert abs(counts["train"] - 240) <= 2 and abs(counts["test"] - 30) <= 2


def test_stratified_is_reproducible_and_skips_empty_parts(many_samples):
    """同样的输入和种子，结果相同；比例为 0 的份一个样本都不分。"""
    samples = many_samples(100)
    method = SPLITTERS.get("stratified")
    assert method(samples, seed=1) == method(list(reversed(samples)), seed=1)
    assert "test" not in method(samples, ratios=(0.9, 0.1, 0.0)).values()


# ---------------------------------------------------------------- 划分服务
def config(split=None):
    """一份数据集配置，可以带 split 段。"""
    data = {
        "name": "helmet",
        "source": {"format": "voc", "dir": "helmet"},
        "classes": ["helmet", "head"],
    }
    if split is not None:
        data["split"] = split
    return parse_dataset_config(data, name="helmet", where="configs/datasets/helmet.yaml")


def test_service_uses_hash_by_default(many_samples):
    """不写 split 段：用 hash 划分，参数取签名里的默认值。"""
    result = split_samples(config(), many_samples(100))
    assert result.split.method == "hash"
    assert result.split.params == {
        "ratios": [0.8, 0.1, 0.1],
        "salt": "",
    }  # 和写进 split.json 再读回来一样
    assert result.split.assignment == SPLITTERS.get("hash")(many_samples(100))


def test_service_checks_params_against_the_signature(many_samples):
    """参数名写错：报出“文件 › split.params”，提示最相近的参数名。"""
    with pytest.raises(ConfigError) as info:
        split_samples(
            config({"method": "hash", "params": {"ratio": [0.8, 0.1, 0.1]}}), many_samples(10)
        )
    assert info.value.message.startswith("configs/datasets/helmet.yaml › split.params：")
    assert "是不是想写 ratios" in info.value.hint


def test_service_unknown_method_suggests(many_samples):
    """方法名写错：提示最相近的方法名。"""
    with pytest.raises(NotRegisteredError) as info:
        split_samples(config({"method": "groups"}), many_samples(10))
    assert "是不是想写 group" in info.value.hint


def test_service_counts_each_part_and_warns_about_small_classes(many_samples):
    """统计每一份的图片数和各类目标数；某一份里某类目标太少时告警。"""
    samples = many_samples(100)
    result = split_samples(config({"min_per_class": 3}), samples)
    assert sum(c["images"] for c in result.counts.values()) == 100
    assert list(result.counts["test"]["objects"]) == ["helmet", "head"]  # 类别表里的都列出来
    small = [p for p in ("train", "val", "test") if result.counts[p]["objects"]["head"] < 3]
    assert len(result.warnings) == len(small)
    assert all("head 只有" in w for w in result.warnings)


def test_empty_part_is_reported():
    """比例不为 0 的份一张图都没有时告警（组太少的 group 划分常见）；比例为 0 的份不告警。"""
    empty = {"images": 0, "objects": {"helmet": 0, "head": 0}}
    counts = {
        "train": {"images": 9, "objects": {"helmet": 9, "head": 9}},
        "val": empty,
        "test": empty,
    }
    warnings = small_class_warnings(counts, ("helmet", "head"), 5, (0.9, 0.1, 0.0))
    assert len(warnings) == 1 and warnings[0].startswith("val 一张图都没有")


def test_freezing_puts_exactly_the_frozen_samples_into_test(many_samples):
    """冻结测试集：指定的样本一律进测试集，其余样本一个都不进。"""
    samples = many_samples(100)
    frozen = {s.id for s in samples[:7]} | {"site09/gone.jpg"}  # 已经不在数据里的样本自然忽略
    result = split_samples(config(), samples, frozen_test=frozen)
    assert set(result.split.ids("test")) == {s.id for s in samples[:7]}

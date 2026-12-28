"""评估前的关口：权重、数据集版本、类别表；默认用训练时版本的测试集；用别的数据要明确允许，并统计重叠。"""

import pytest

from pitchside_ads.eval.gate import GateError, check_gate


def test_default_is_the_test_split_of_the_training_version(trained_model, dataset_version):
    """不指定数据时：用训练时那个数据集版本的测试集。"""
    target = check_gate(trained_model.card.ref)
    assert (target.version.version, target.part, target.other_data) == (
        dataset_version.version,
        "test",
        False,
    )
    assert [s.id for s in target.samples] == dataset_version.split().ids("test")
    assert (target.images / target.samples[0].id).is_file() and target.overlap is None


def test_replaced_weights_stop_the_evaluation(trained_model):
    """权重被替换：md5 对不上，评估不开始。"""
    trained_model.weights.write_bytes(b"someone else's weights")
    with pytest.raises(GateError) as info:
        check_gate(trained_model.card.ref)
    assert "被替换过" in info.value.problems[0]


def test_other_data_must_be_allowed_and_classes_must_match(trained_model, other_version):
    """另一个版本：不允许时报错；允许了，类别顺序不同也报错。问题一次列全。"""
    swapped = other_version(("head", "helmet"))
    with pytest.raises(GateError) as info:
        check_gate(trained_model.card.ref, data=f"helmet@{swapped.version}")
    assert len(info.value.problems) == 2
    assert (
        "--allow-other-data" in info.value.problems[0]
        and "顺序也必须一致" in info.value.problems[1]
    )
    with pytest.raises(GateError) as info:
        check_gate(trained_model.card.ref, data=f"helmet@{swapped.version}", allow_other_data=True)
    assert len(info.value.problems) == 1


def test_other_data_counts_the_overlap_with_the_training_set(trained_model, other_version):
    """允许用别的数据评估：统计与训练集内容相同的图片数。这里另一个版本用的是同一批图，测训练集时全部重叠。"""
    same = other_version()
    target = check_gate(
        trained_model.card.ref, data=f"helmet@{same.version}", part="train", allow_other_data=True
    )
    assert target.other_data and target.overlap == len(target.samples) == 8
    assert (
        check_gate(
            trained_model.card.ref, data=f"helmet@{same.version}", allow_other_data=True
        ).overlap
        == 0
    )

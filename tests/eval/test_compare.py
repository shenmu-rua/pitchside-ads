"""只比较能比较的：可比较指纹相同的评估才放进同一张表。"""

from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.eval.compare import group_by_comparable, list_evaluations


def evaluate(*args):
    result = CliRunner().invoke(cli, ["eval", "run", *args])
    assert result.exit_code == 0, result.output


def test_only_comparable_evaluations_share_a_table(trained_model):
    """测试集上评两次（条件相同）、验证集上评一次：比较时只有前两次在同一张表，另一次单独成组。"""
    ref = trained_model.card.ref
    evaluate(ref)
    evaluate(ref)
    evaluate(ref, "--part", "val")
    groups = group_by_comparable(list_evaluations("helmet"))
    assert sorted(len(g) for g in groups) == [1, 2]
    output = CliRunner().invoke(cli, ["eval", "compare", "--dataset", "helmet"]).stdout
    assert "另有" in output and "未列入" in output
    everything = CliRunner().invoke(cli, ["eval", "compare", "--all-groups"]).stdout
    assert everything.count("可比较指纹") == 2


def test_other_datasets_are_filtered_out(trained_model):
    """按数据集筛选：别的数据集的评估不出现。"""
    evaluate(trained_model.card.ref)
    assert list_evaluations("fire") == [] and len(list_evaluations("helmet")) == 1

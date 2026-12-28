"""模型目录：只读模型说明就能列出、筛选、排序；按引用、别名、显示名查找；别名唯一；核对权重 md5。"""

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.models.catalog import (
    ModelNotFoundError,
    find_model,
    list_models,
    set_alias,
    verify_weights,
)


def test_list_reads_only_the_cards(make_model):
    """列出模型只读 model.json：权重文件不在也照样列得出来；新的在前；可按数据集筛选。"""
    make_model("20261214-100000-aaaa", weights=False, mAP50=0.7)
    make_model("20261214-110000-bbbb", mAP50=0.9)
    make_model("20261214-120000-cccc", dataset="fire@0a1b2c3d4e5f", mAP50=0.5)
    assert [e.card.ref.split("/")[-1] for e in list_models()] == [
        "20261214-120000-cccc",
        "20261214-110000-bbbb",
        "20261214-100000-aaaa",
    ]
    assert (
        len(list_models(dataset="helmet")) == 2
        and len(list_models(dataset="fire@0a1b2c3d4e5f")) == 1
    )


def test_sort_by_metric_puts_missing_values_last(make_model):
    """按指标从高到低排；没有这个指标的模型排在最后。"""
    make_model("20261214-100000-aaaa", mAP50=0.7)
    make_model("20261214-110000-bbbb")
    make_model("20261214-120000-cccc", mAP50=0.9)
    assert [e.card.metrics.get("mAP50") for e in list_models(sort="mAP50")] == [0.9, 0.7, None]


def test_find_by_ref_alias_display_name_or_prefix(make_model):
    """引用、别名、显示名、运行编号的前几位，都能找到同一个模型；找不到时列出已有的模型。"""
    card = make_model("20261214-103012-a7c1")
    set_alias(card.ref, "helmet-prod")
    for name in (card.ref, "helmet-prod", card.display_name, "20261214-1030"):
        assert find_model(name).card.ref == card.ref
    with pytest.raises(ModelNotFoundError) as info:
        find_model("nothing")
    assert card.display_name in info.value.hint


def test_an_alias_points_to_one_model(make_model):
    """同一个别名只能指向一个模型：给另一个模型起同样的别名，原来的那个被摘掉。"""
    a = make_model("20261214-100000-aaaa")
    b = make_model("20261214-110000-bbbb")
    assert set_alias(a.ref, "helmet-prod") is None
    assert set_alias(b.ref, "helmet-prod") == a.ref
    assert find_model("helmet-prod").card.ref == b.ref
    assert find_model(a.ref).card.aliases == []


def test_verify_weights_notices_a_replaced_file(make_model, workspace):
    """权重文件被替换：md5 对不上，报告出来。"""
    card = make_model("20261214-103012-a7c1")
    entry = find_model(card.ref)
    assert verify_weights(entry) == []
    entry.weights.write_bytes(b"someone else's weights")
    assert "被替换过" in verify_weights(entry)[0]


def test_model_commands(make_model):
    """pitchside model list / alias / show：列表按指标排序；show 核对权重，被替换时退出码 1。"""
    make_model("20261214-100000-aaaa", mAP50=0.7, **{"mAP50-95": 0.4})
    card = make_model("20261214-110000-bbbb", mAP50=0.9, **{"mAP50-95": 0.5})
    runner = CliRunner()
    listing = runner.invoke(cli, ["model", "list", "--sort", "mAP50"]).stdout.splitlines()
    assert listing[0].split()[0] == "显示名" and "0.900" in listing[1]
    assert (
        "别名 helmet-prod → helmet/train/20261214-110000-bbbb"
        in runner.invoke(cli, ["model", "alias", card.ref, "helmet-prod"]).stdout
    )
    shown = runner.invoke(cli, ["model", "show", "helmet-prod"])
    assert shown.exit_code == 0 and "md5 一致" in shown.stdout
    find_model("helmet-prod").weights.write_bytes(b"x")
    assert runner.invoke(cli, ["model", "show", "helmet-prod"]).exit_code == 1

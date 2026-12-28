"""错误分析：漏检与四种误检；按类别、大小统计；样例图。"""

from click.testing import CliRunner
from PIL import Image

from pitchside_ads.cli import cli
from pitchside_ads.common import draw
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.runs import list_runs
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.eval.analysis import analyze, choose_thresholds, summarize
from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.prediction import Detection


def test_each_kind_of_mistake_by_hand():
    """一张图两个目标：helmet 被找到，又多了一个重复框；head 被认成 helmet；一个框偏了；一个背景误报；还有一个漏检。"""
    sample = Sample(
        "a.jpg", 200, 200, "labeled",
        (Obj("helmet", Box(0, 0, 40, 40)), Obj("head", Box(100, 100, 140, 140)), Obj("helmet", Box(150, 0, 190, 40))),
    )  # fmt: skip
    found = [
        Detection("helmet", 0.9, 0, 0, 40, 40),  # 找到了
        Detection("helmet", 0.8, 2, 2, 40, 40),  # 重复框
        Detection("helmet", 0.7, 100, 100, 140, 140),  # 类别错：其实是 head
        Detection("helmet", 0.6, 165, 15, 205, 55),  # 定位不准：和右上角的 helmet 有重合，但不够
        Detection("head", 0.5, 60, 150, 90, 180),  # 背景误报
        Detection("head", 0.1, 100, 100, 140, 140),  # 置信度太低，不看
    ]
    errors = analyze([sample], {"a.jpg": found})
    assert [(e.kind, e.cls, e.truth) for e in errors] == [
        ("duplicate", "helmet", None),
        ("class", "helmet", "head"),
        ("localization", "helmet", None),
        ("background", "head", None),
        ("missed", "head", None),
        ("missed", "helmet", None),
    ]
    summary = summarize(errors, ["helmet", "head"])
    assert summary["total"] == {
        "missed": 2,
        "duplicate": 1,
        "class": 1,
        "localization": 1,
        "background": 1,
    }
    assert (
        summary["confused"] == {"head → helmet": 1} and summary["by_size"]["medium"]["missed"] == 2
    )


def test_eval_errors_draws_sample_images(trained_model):
    """pitchside eval errors：输出统计表，样例图和 summary.json 写进评估运行的 errors/ 目录。"""
    runner = CliRunner()
    assert (
        runner.invoke(cli, ["eval", "run", trained_model.card.ref, "--part", "train"]).exit_code
        == 0
    )
    [record] = list_runs(stage="eval")
    result = runner.invoke(cli, ["eval", "errors", record["ref"]])
    assert result.exit_code == 0, result.output
    assert "漏检" in result.stdout and "背景误报" in result.stdout
    summary = read_json(get_workspace() / record["dir"] / "errors" / "summary.json")
    images = [p for paths in summary["samples"].values() for p in paths]
    assert images and all((get_workspace() / record["dir"] / p).is_file() for p in images)


def test_without_a_chinese_font_labels_fall_back(tmp_path, monkeypatch):
    """找不到中文字体：照样能画，调用者改用类别名；PITCHSIDE_FONT 可以指定字体文件。"""
    monkeypatch.setattr(draw, "FONT_CANDIDATES", ())
    monkeypatch.delenv(draw.ENV_FONT, raising=False)
    assert draw.find_font() is None
    image = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48), "gray").save(image)
    draw.draw_boxes(image, [draw.DrawBox((5, 20, 30, 40), "helmet 0.90")], tmp_path / "out.jpg")
    assert (tmp_path / "out.jpg").is_file()
    monkeypatch.setenv(draw.ENV_FONT, str(image))  # 只要文件存在就选它
    assert draw.find_font() == image


# ---------------------------------------------------------------- 每类推理阈值
def test_threshold_is_the_most_precise_point_with_enough_recall():
    """4 个真实框，5 个预测框按置信度依次是 对、错、对、对、对。
    切在 0.6：召回率 3/4；切在 0.5：召回率 1、精确率 4/5。要求召回率不低于 0.9，只能选 0.5。"""
    boxes = [(0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10), (60, 0, 70, 10)]
    sample = Sample("a.jpg", 100, 100, "labeled", tuple(Obj("helmet", Box(*b)) for b in boxes))
    found = [
        Detection("helmet", s, *b)
        for s, b in zip((0.9, 0.7, 0.6, 0.5), (boxes[0], boxes[1], boxes[2], boxes[3]), strict=True)
    ]
    found.append(Detection("helmet", 0.8, 80, 80, 90, 90))  # 置信度 0.8 的误报
    chosen = choose_thresholds([sample], {"a.jpg": found}, ["helmet"], min_recall=0.9)
    assert chosen["helmet"] == {"threshold": 0.5, "precision": 0.8, "recall": 1.0, "reached": True}
    lenient = choose_thresholds([sample], {"a.jpg": found}, ["helmet"], min_recall=0.25)
    assert lenient["helmet"]["threshold"] == 0.9  # 召回率只要四分之一：切在最高的 0.9，精确率是 1


def test_apply_thresholds_writes_them_into_the_model_card(trained_model):
    """--apply-thresholds：每类阈值写进模型说明，并记下来自哪一次评估；pitchside model show 能看到。"""
    runner = CliRunner()
    assert (
        runner.invoke(cli, ["eval", "run", trained_model.card.ref, "--part", "val"]).exit_code == 0
    )
    [record] = list_runs(stage="eval")
    result = runner.invoke(cli, ["eval", "errors", record["ref"], "--apply-thresholds"])
    assert result.exit_code == 0, result.output
    assert "已写进模型说明" in result.stdout
    card = find_model(trained_model.card.ref).card
    assert (
        set(card.thresholds) <= {"helmet", "head"}
        and card.thresholds
        and card.thresholds_from == record["ref"]
    )
    assert "推理阈值" in runner.invoke(cli, ["model", "show", trained_model.card.ref]).stdout

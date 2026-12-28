"""检查项：每一项声明代价、关口和问题代码；只读样本、只提出建议动作。"""

import pytest

from pitchside_ads.common.fingerprint import HashCache
from pitchside_ads.data.convert.export import export_training
from pitchside_ads.data.core.model import Box, Obj, Sample, Split
from pitchside_ads.data.validate.registry import (
    CHECKS,
    Context,
    Exported,
    ImageData,
    all_codes,
    check,
    meta,
)
from pitchside_ads.data.validate.runner import run_post
from pitchside_ads.data.validate.snapshot import take_snapshot

CLASSES = ("helmet", "head")


def visit(name, sample, **params):
    """用默认的环境检查一个样本，返回发现的问题。"""
    return list(CHECKS.get(name)(**params).visit(sample, Context(CLASSES)))


def labeled(*boxes, cls="helmet"):
    """一个 64×48 的已标注样本。"""
    return Sample("a.jpg", 64, 48, "labeled", tuple(Obj(cls, Box(*b)) for b in boxes))


# ---------------------------------------------------------------- 检查项表
def test_each_check_declares_cost_gate_and_codes():
    """每个检查项都声明了代价、关口和问题代码。"""
    assert meta("boxes") == {
        "cost": "light",
        "gate": "pre",
        "codes": ("out_of_bounds", "degenerate", "too_small"),
        "cacheable": False,  # D4 第 6 步新增的声明：结论能不能按文件内容缓存
    }
    assert all_codes()["unknown_class"] == "classes"
    assert {"boxes", "classes", "labels"} <= set(CHECKS.names())


def test_bad_declarations_are_rejected():
    """代价、关口写错，或者没声明问题代码：登记时就报错。"""
    with pytest.raises(ValueError):
        check("demo", description="演示", cost="medium", gate="pre", codes=("x",))
    with pytest.raises(ValueError):
        check("demo", description="演示", cost="light", gate="pre", codes=())


# ---------------------------------------------------------------- boxes
def test_boxes_finds_degenerate_out_of_bounds_and_tiny_boxes():
    """宽为 0 是错误；越界是警告（建议裁剪）；过小是警告。target 是从 0 起的目标序号。"""
    issues = visit("boxes", labeled((10, 10, 10, 20), (50, 5, 70, 20), (1, 1, 2.5, 2.5)))
    assert [(i.code, i.severity, i.target, i.action) for i in issues] == [
        ("degenerate", "error", 0, "drop_object"),
        ("out_of_bounds", "warning", 1, "clip_box"),
        ("too_small", "warning", 2, "drop_object"),
    ]
    assert "超出图片 6 像素" in issues[1].message


def test_boxes_min_size_is_a_parameter():
    """“过小”的阈值是参数：调小之后，同一个框不再报告。"""
    assert visit("boxes", labeled((1, 1, 2.5, 2.5)), min_size=1) == []


# ---------------------------------------------------------------- classes、labels
def test_classes_finds_classes_outside_the_table():
    """类别不在类别表里：错误，建议丢弃这个目标。"""
    [issue] = visit("classes", labeled((1, 1, 10, 10), cls="person"))
    assert (issue.code, issue.severity, issue.action) == ("unknown_class", "error", "drop_object")


def test_labels_warns_about_unlabeled_samples():
    """未标注的样本：警告，建议丢弃；确认无目标的样本没有问题。"""
    [issue] = visit("labels", Sample("a.jpg", 64, 48, "unlabeled"))
    assert (issue.code, issue.action) == ("unlabeled", "drop_sample")
    assert visit("labels", Sample("b.jpg", 64, 48, "no_objects")) == []


# ---------------------------------------------------------------- 重检查：readable、duplicates
def test_readable_finds_truncated_images(tmp_path, make_image):
    """截断的图片：只读文件头时看不出来，完整解码时报错误，建议丢弃样本。"""
    good = make_image(tmp_path / "good.jpg")
    bad = make_image(tmp_path / "bad.jpg", size=(200, 150))
    bad.write_bytes(bad.read_bytes()[:400])  # 只留下前 400 个字节，模拟下载到一半
    readable = CHECKS.get("readable")()
    ctx = Context(CLASSES)
    assert (
        list(readable.visit(Sample("good.jpg", 64, 48, "no_objects"), ctx, ImageData(good))) == []
    )
    [issue] = readable.visit(Sample("bad.jpg", 200, 150, "no_objects"), ctx, ImageData(bad))
    assert (issue.code, issue.severity, issue.action) == ("unreadable", "error", "drop_sample")


def test_duplicates_finds_same_content_under_another_name(tmp_path, make_image):
    """内容完全相同的两张图（文件名不同）：后出现的报告警告，指出和哪张相同。"""
    a = make_image(tmp_path / "a.jpg")
    b = tmp_path / "b.jpg"
    b.write_bytes(a.read_bytes())
    c = make_image(tmp_path / "c.jpg", size=(30, 30))
    duplicates = CHECKS.get("duplicates")()
    ctx = Context(CLASSES)
    issues = [
        i
        for name, path in (("a.jpg", a), ("b.jpg", b), ("c.jpg", c))
        for i in duplicates.visit(Sample(name, 64, 48, "no_objects"), ctx, ImageData(path))
    ]
    assert [(i.sample, i.code) for i in issues] == [("b.jpg", "duplicate")]
    assert "a.jpg" in issues[0].message


def test_image_data_reads_each_file_at_most_once(tmp_path, make_image):
    """一次读图，多处共享：内容和哈希都要用时，文件只读一次；哈希在缓存里时，一次都不用读。"""
    path = make_image(tmp_path / "a.jpg")
    with HashCache(tmp_path / "c.sqlite") as cache:
        data = ImageData(path, cache)
        data.bytes()
        data.hash()
        data.bytes()
        assert data.reads == 1
        again = ImageData(path, cache)
        assert again.hash() == data.hash() and again.reads == 0


# ---------------------------------------------------------------- 后置检查：coverage、yaml_valid、跨划分重复
def exported_demo(demo_dataset, tmp_path, parts):
    """把演示数据按给定的去向导出，返回（快照, 导出结果）。parts 是 样本身份 → 份。"""
    images, samples = demo_dataset
    split = Split("manual", {}, {s.id: parts.get(s.id, "train") for s in samples})
    folder = tmp_path / "export" / "yolo"
    export_training(samples, split, folder, classes=CLASSES, images=images)
    return take_snapshot(samples, images, tmp_path, "fp1:sha256:aa"), Exported(split, folder)


def post_issues(name, demo_dataset, tmp_path, parts):
    snapshot, exported = exported_demo(demo_dataset, tmp_path, parts)
    return list(CHECKS.get(name)().inspect(exported, Context(CLASSES, snapshot)))


def test_coverage_finds_a_part_missing_a_class(demo_dataset, tmp_path):
    """验证集里只有一张没有 head 的图：报错误“val 里一个 head 都没有”。空的份不在这里检查。"""
    issues = post_issues("coverage", demo_dataset, tmp_path, {"site02/cam2_0001.jpg": "val"})
    assert [i.message for i in issues] == ["val 里一个 head 都没有"]


def test_yaml_valid_checks_the_generated_file(demo_dataset, tmp_path):
    """程序生成的 data.yaml 没有问题；手改出 path、改了类别名之后，各报一个错误。"""
    snapshot, exported = exported_demo(demo_dataset, tmp_path, {})
    check_yaml = CHECKS.get("yaml_valid")()
    assert list(check_yaml.inspect(exported, Context(CLASSES, snapshot))) == []
    data_yaml = exported.folder / "data.yaml"
    data_yaml.write_text(
        data_yaml.read_text(encoding="utf-8").replace("- head", "- person") + "path: .\n",
        encoding="utf-8",
    )
    messages = [i.message for i in check_yaml.inspect(exported, Context(CLASSES, snapshot))]
    assert len(messages) == 2 and any("不应写 path" in m for m in messages)


def test_duplicates_across_parts_is_leakage(demo_dataset, tmp_path):
    """内容相同的两张图分进了不同的份：后置关口报错误（测试集泄漏）。"""
    images, _ = demo_dataset
    (images / "site02" / "unlabeled.jpg").write_bytes(
        (images / "site02" / "cam2_0001.jpg").read_bytes()
    )
    issues = post_issues("duplicates", demo_dataset, tmp_path, {"site02/unlabeled.jpg": "test"})
    assert [(i.sample, i.code, i.severity) for i in issues] == [
        ("site02/unlabeled.jpg", "cross_split_duplicate", "error")
    ]


def test_run_post_runs_every_post_check(demo_dataset, tmp_path):
    """后置质检执行全部后置检查项，包括跨划分的重复图；前置专用的检查项不参与。"""
    from pitchside_ads.data.core.config import parse_dataset_config

    parts = {"site01/cam1_0001.jpg": "val", "site02/portrait.jpg": "test"}
    snapshot, exported = exported_demo(demo_dataset, tmp_path, parts)
    data = {
        "name": "helmet",
        "source": {"format": "voc", "dir": "helmet"},
        "classes": list(CLASSES),
    }
    report = run_post(exported, snapshot, parse_dataset_config(data, name="helmet", where="cfg"))
    assert report.failed == {}
    found: dict[str, list[str]] = {}
    for issue in report.issues:
        found.setdefault(issue.check, []).append(issue.code)
    # train 里只剩没有 head 的图，test 里只有一张竖拍的 head：各缺一个类别
    assert found["coverage"] == ["missing_class", "missing_class"]
    # 演示数据里几张纯色的图内容完全相同，又被分进了不同的份：后置关口报跨划分重复
    assert set(found["duplicates"]) == {"cross_split_duplicate"}
    assert set(found) == {"coverage", "duplicates"}

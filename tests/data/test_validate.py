"""质检的骨架：只读快照、问题与报告、执行器、清洗。"""

import dataclasses
import types
from pathlib import Path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import HashCache
from pitchside_ads.data.core.config import parse_dataset_config
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.validate.cache import ConclusionCache
from pitchside_ads.data.validate.clean import apply_clean, check_policy, handles
from pitchside_ads.data.validate.report import Issue, Report
from pitchside_ads.data.validate.runner import run_pre
from pitchside_ads.data.validate.snapshot import take_snapshot


# ---------------------------------------------------------------- 只读快照
def test_snapshot_yields_samples_one_by_one(demo_dataset, tmp_path):
    """快照用生成器逐个产出样本，内容与原来的样本一致。"""
    images, samples = demo_dataset
    snapshot = take_snapshot(samples, images, tmp_path, "fp1:sha256:aa")
    stream = snapshot.iter_samples()
    assert isinstance(stream, types.GeneratorType)
    assert list(stream) == sorted(samples, key=lambda s: s.id)
    assert snapshot.image_path(samples[0]) == images / samples[0].id


def test_samples_in_a_snapshot_cannot_be_modified(demo_dataset, tmp_path):
    """检查项想修改快照里的样本：直接报错（SRS FR-QC-08 的验收要点）。"""
    images, samples = demo_dataset
    sample = next(take_snapshot(samples, images, tmp_path, "fp1:sha256:aa").iter_samples())
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.status = "no_objects"  # type: ignore[misc]


def test_snapshot_fingerprint_follows_the_data(demo_dataset, tmp_path):
    """快照的指纹由样本清单和原始数据决定：任何一个变了，指纹就变。"""
    images, samples = demo_dataset
    a = take_snapshot(samples, images, tmp_path / "a", "fp1:sha256:aa").fingerprint
    b = take_snapshot(list(reversed(samples)), images, tmp_path / "b", "fp1:sha256:aa").fingerprint
    c = take_snapshot(samples[1:], images, tmp_path / "c", "fp1:sha256:aa").fingerprint
    d = take_snapshot(samples, images, tmp_path / "d", "fp1:sha256:bb").fingerprint
    assert a == b and len({a, c, d}) == 3


# ---------------------------------------------------------------- 问题与报告
def test_issue_knows_where_and_what_to_do():
    """问题写清检查项、代码、严重程度、位置和建议动作；写进报告时省略空的字段。"""
    issue = Issue(
        "boxes", "out_of_bounds", "warning", "框超出右边界 4 像素", "a.jpg", 1, "clip_box"
    )
    assert issue.to_dict() == {
        "check": "boxes",
        "code": "out_of_bounds",
        "severity": "warning",
        "message": "框超出右边界 4 像素",
        "sample": "a.jpg",
        "target": 1,
        "action": "clip_box",
    }
    assert Issue.from_dict(issue.to_dict()) == issue
    assert "sample" not in Issue("coverage", "missing_class", "error", "test 里没有 head").to_dict()


def test_issue_severity_and_action_are_checked():
    """严重程度、建议动作只能取规定的值：写错说明检查项有缺陷。"""
    with pytest.raises(ValueError):
        Issue("x", "y", "fatal", "说明")
    with pytest.raises(ValueError):
        Issue("x", "y", "error", "说明", action="fix_it")


def test_report_counts_and_merges():
    """报告统计各严重程度的数量；前置、后置两份报告可以合并，快照取后一份的。"""
    pre = Report(
        "fp1:sha256:aa",
        [Issue("boxes", "degenerate", "error", "宽为 0", "a.jpg", 0, "drop_object")],
    )
    pre.skipped["duplicates"] = "演示"
    post = Report(
        "fp1:sha256:bb", [Issue("coverage", "missing_class", "error", "test 里没有 head")]
    )
    post.failed["yaml_valid"] = "检查项自身异常"
    merged = pre.merge(post)
    assert merged.count("error") == 2 and len(merged.errors()) == 2
    assert merged.summary() == "共 2 个错误、0 个警告、0 个提示；跳过 1 项；出错 1 项"
    assert merged.to_dict()["snapshot"] == "fp1:sha256:bb"


# ---------------------------------------------------------------- 执行器：前置质检
DIRTY = [
    Sample("a.jpg", 64, 48, "labeled", (Obj("helmet", Box(50, 5, 70, 20)),)),  # 越界
    Sample("b.jpg", 64, 48, "labeled", (Obj("person", Box(1, 1, 20, 20)),)),  # 表外类别
    Sample("c.jpg", 64, 48, "unlabeled"),  # 未标注
]


def config(checks=None):
    """一份数据集配置，可以带 checks 段。"""
    data = {
        "name": "helmet",
        "source": {"format": "voc", "dir": "helmet"},
        "classes": ["helmet", "head"],
    }
    if checks is not None:
        data["checks"] = checks
    return parse_dataset_config(data, name="helmet", where="configs/datasets/helmet.yaml")


def snapshot_of(samples, tmp_path):
    return take_snapshot(samples, tmp_path, tmp_path, "fp1:sha256:aa")


def test_pre_gate_reports_every_light_problem(tmp_path):
    """前置质检一次报出全部轻检查的问题；报告记下快照的指纹。"""
    report = run_pre(snapshot_of(DIRTY, tmp_path), config())
    assert sorted(i.code for i in report.issues) == ["out_of_bounds", "unknown_class", "unlabeled"]
    assert report.snapshot.startswith("fp1:sha256:")


def test_disabled_check_is_reported_with_its_reason(tmp_path):
    """停用的检查项不执行，报告里列出它和原因；停用不写原因时报错。"""
    report = run_pre(
        snapshot_of(DIRTY, tmp_path), config({"labels": {"enabled": False, "reason": "演示"}})
    )
    assert report.skipped == {"labels": "演示"}
    assert "unlabeled" not in {i.code for i in report.issues}
    with pytest.raises(ConfigError, match="停用必须写原因"):
        run_pre(snapshot_of(DIRTY, tmp_path), config({"labels": {"enabled": False}}))


def test_a_broken_check_does_not_stop_the_others(tmp_path, extra_checks):
    """某个检查项自身出错：只把它记为“出错”，其余检查的结果完整（SRS FR-QC-09 的验收要点）。"""

    class Broken:
        def visit(self, sample, ctx):
            raise RuntimeError("检查项自己的缺陷")

    extra_checks(Broken, name="broken")
    report = run_pre(snapshot_of(DIRTY, tmp_path), config())
    assert "RuntimeError" in report.failed["broken"]
    assert len(report.issues) == 3


def test_heavy_checks_wait_for_light_ones(tmp_path, extra_checks):
    """先轻后重：轻检查发现了清洗处理不了的错误，就不执行重检查；能处理时照常执行；--light 只执行轻检查。"""
    seen = []

    class Heavy:
        def visit(self, sample, ctx, image):  # 重检查多一个参数：共享的图片内容（D4 第 5 步）
            seen.append(sample.id)
            return []

    extra_checks(Heavy, name="heavy_demo", cost="heavy")
    report = run_pre(snapshot_of(DIRTY, tmp_path), config())
    assert seen == [] and "没有执行重检查" in report.stopped
    run_pre(snapshot_of(DIRTY, tmp_path), config(), handled=lambda issue: True)
    assert seen == ["a.jpg", "b.jpg", "c.jpg"]
    assert (
        "只执行了轻检查" in run_pre(snapshot_of(DIRTY, tmp_path), config(), light_only=True).stopped
    )


# ---------------------------------------------------------------- 检查结论缓存
def test_second_full_check_reads_no_image(tmp_path, make_image, monkeypatch):
    """第二次完整检查：文件哈希和“能解码”的结论都来自缓存，一张图都不用读（SRS NFR-PERF-04）。"""
    images = tmp_path / "images"
    samples = [Sample(f"{i}.jpg", 64, 48, "no_objects") for i in range(4)]
    for s in samples:
        make_image(images / s.id, size=(64, 48))
    reads = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: reads.append(self.name) or real(self))

    def full_check():
        with (
            HashCache(tmp_path / "h.sqlite") as cache,
            ConclusionCache(tmp_path / "c.sqlite") as conclusions,
        ):
            snapshot = take_snapshot(samples, images, tmp_path / "snap", "fp1:sha256:aa")
            return run_pre(snapshot, config(), cache=cache, conclusions=conclusions), conclusions

    first, _ = full_check()
    assert sorted(reads) == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]  # 每张图只读一次（两个重检查共享）
    reads.clear()
    second, conclusions = full_check()
    assert reads == [] and conclusions.hits == 4
    assert second.issues == first.issues


def test_cached_conclusion_follows_the_file_content(tmp_path, make_image):
    """结论按“检查项、参数、文件内容”缓存：内容相同的另一个文件复用结论，并填上自己的样本身份。"""
    images = tmp_path / "images"
    bad = make_image(images / "a.jpg", size=(200, 150))
    bad.write_bytes(bad.read_bytes()[:400])
    (images / "b.jpg").write_bytes(bad.read_bytes())
    samples = [Sample("a.jpg", 200, 150, "no_objects"), Sample("b.jpg", 200, 150, "no_objects")]
    cfg = config({"duplicates": {"enabled": False, "reason": "这里只看结论缓存"}})
    with ConclusionCache(tmp_path / "c.sqlite") as conclusions:
        report = run_pre(
            take_snapshot(samples, images, tmp_path, "fp1:sha256:aa"), cfg, conclusions=conclusions
        )
        assert [(i.sample, i.code) for i in report.issues] == [
            ("a.jpg", "unreadable"),
            ("b.jpg", "unreadable"),
        ]
        assert conclusions.hits == 1  # b.jpg 与 a.jpg 内容相同，复用了结论


# ---------------------------------------------------------------- 清洗
def test_clean_applies_only_the_configured_actions(tmp_path):
    """清洗只执行 clean 段启用了的建议动作：越界的框被裁剪；未标注的样本被丢弃；表外类别没启用，原样保留。"""
    report = run_pre(snapshot_of(DIRTY, tmp_path), config())
    policy = {"clip_box": ("out_of_bounds",), "drop_sample": ("unlabeled",)}
    result = apply_clean(DIRTY, report.issues, policy)
    assert [s.id for s in result.samples] == ["a.jpg", "b.jpg"]
    assert result.samples[0].objects[0].box == Box(50, 5, 64, 20)
    assert result.samples[1] == DIRTY[1]
    assert sorted(i.code for i in result.applied) == ["out_of_bounds", "unlabeled"]


def test_sample_whose_objects_are_all_removed_becomes_unlabeled(tmp_path):
    """已标注的样本，全部目标都被清洗掉：改成“未标注”，不能冒充“确认没有目标”的负样本。"""
    report = run_pre(snapshot_of(DIRTY, tmp_path), config())
    [result] = [
        s
        for s in apply_clean(DIRTY, report.issues, {"drop_object": ("unknown_class",)}).samples
        if s.id == "b.jpg"
    ]
    assert (result.status, result.objects) == ("unlabeled", ())


def test_clean_policy_codes_are_checked():
    """clean 段写了不存在的问题代码：报错并提示相近的代码。"""
    with pytest.raises(ConfigError) as info:
        check_policy({"drop_sample": ("unreadble",)}, where="cfg")
    assert "是不是想写 unreadable" in info.value.hint
    assert handles({"drop_sample": ("unlabeled",)})(
        Issue("labels", "unlabeled", "warning", "x", "c.jpg", None, "drop_sample")
    )


def test_clipping_a_box_keeps_the_rest_of_the_object(task_objects):
    """裁剪只换框，轮廓、关键点、难例标记原样保留：分割标注经过清洗不会悄悄变成普通的框。"""
    obj = dataclasses.replace(task_objects["segment"], box=Box(-5, 5, 30, 25), difficult=True)
    sample = Sample("a.jpg", 64, 48, "labeled", (obj,))
    issue = Issue("boxes", "out_of_bounds", "warning", "框超出左边界", "a.jpg", 0, "clip_box")
    [cleaned] = apply_clean([sample], [issue], {"clip_box": ("out_of_bounds",)}).samples
    assert cleaned.objects == (dataclasses.replace(obj, box=Box(0, 5, 30, 25)),)

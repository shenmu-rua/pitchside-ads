"""编排与 pitchside data prepare：读取 → 划分 → 生成版本；输入和设置没变时复用，任何一个变了就生成新版本。"""

from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_yaml
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.service import new_dataset_config
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.data.core.version import VersionNotFoundError, list_versions, verify_version
from pitchside_ads.data.pipeline import QualityError, prepare


def run_prepare():
    """在一次运行里执行 prepare，返回（结果，运行引用）。"""
    with start_run("data", dataset="helmet") as run:
        result = prepare(load_dataset_config("helmet"), run=run)
    return result, run.ref


def test_prepare_creates_a_version_that_knows_its_lineage(workspace, raw_helmet):
    """新生成的版本：dataset.json 写明生成它的运行、计数与设置；data.yaml 可用；核对通过。"""
    result, ref = run_prepare()
    info = result.version.info
    assert result.created and info["created_by"] == ref
    assert sum(c["images"] for c in info["counts"].values()) == 24
    assert info["settings"]["split"] == {
        "method": "hash",
        "params": {"ratios": [0.8, 0.1, 0.1], "salt": ""},
        "min_per_class": 5,
    }
    assert read_yaml(result.version.path / info["export"]["data_yaml"])["names"] == [
        "helmet",
        "head",
    ]
    assert result.version.samples() == raw_helmet
    assert verify_version(result.version, deep=True) == []


def test_prepare_reuses_when_nothing_changed(workspace, raw_helmet):
    """原始数据、配置、处理逻辑都没变：复用已有版本，不重新处理。"""
    first, _ = run_prepare()
    second, _ = run_prepare()
    assert not second.created and second.version.version == first.version.version


def test_writing_a_default_value_out_does_not_change_the_version(
    workspace, raw_helmet, write_config
):
    """把默认参数显式写进配置：结果一样，版本也一样。"""
    first, _ = run_prepare()
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\nsplit: {params: {ratios: [0.8, 0.1, 0.1]}}\n",
    )
    second, _ = run_prepare()
    assert second.version.version == first.version.version


def test_changing_settings_makes_a_new_version(workspace, raw_helmet, write_config):
    """改了划分比例：生成新版本，旧版本仍在。"""
    first, _ = run_prepare()
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\nsplit: {params: {ratios: [0.7, 0.2, 0.1]}}\n",
    )
    second, _ = run_prepare()
    assert second.created and second.version.version != first.version.version
    assert len(list_versions("helmet")) == 2


def test_changing_raw_data_makes_a_new_version(workspace, raw_helmet):
    """原始数据里的一张图变了：原始指纹变，处理指纹跟着变，生成新版本。"""
    first, _ = run_prepare()
    image = workspace / "data" / "raw" / "helmet" / "JPEGImages" / raw_helmet[0].id
    image.write_bytes(image.read_bytes() + b"\0")
    second, _ = run_prepare()
    assert second.created and second.version.version != first.version.version


def test_bad_split_param_fails_before_anything_is_written(workspace, raw_helmet, write_config):
    """划分参数写错：在读数据之前就报错，不生成任何版本。"""
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\nsplit: {params: {ratio: [0.8, 0.1, 0.1]}}\n",
    )
    with pytest.raises(ConfigError, match="ratio"):
        run_prepare()
    assert list_versions("helmet") == []


def test_data_prepare_command(workspace, raw_helmet):
    """pitchside data prepare：输出版本、划分、每份数量；第二次说明复用。记录为一次运行。"""
    runner = CliRunner()
    first = runner.invoke(cli, ["data", "prepare", "helmet"])
    assert first.exit_code == 0, first.output
    assert "（新生成）" in first.stdout and "份" in first.stdout and "data.yaml" in first.stdout
    second = runner.invoke(cli, ["data", "prepare", "helmet"])
    assert "复用已有版本" in second.stdout
    records = (workspace / "runs" / "helmet" / "data").glob("*/run.json")
    # 两次运行可能在同一秒里，编号的先后不代表时间的先后，所以不按顺序比较
    assert sorted(read_json(r)["summary"]["created"] for r in records) == [False, True]


# ---------------------------------------------------------------- pitchside data list / verify
def test_data_list_shows_versions(workspace, raw_helmet, write_config):
    """pitchside data list：每个版本一行，写明划分方法、各份图片数和生成它的运行。"""
    runner = CliRunner()
    assert "还没有版本" in runner.invoke(cli, ["data", "list", "helmet"]).stdout
    first, _ = run_prepare()
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\nsplit: {method: random}\n",
    )
    second, _ = run_prepare()
    lines = runner.invoke(cli, ["data", "list", "helmet"]).stdout.splitlines()
    assert lines[0].split()[:3] == ["版本", "生成时间", "划分"]
    assert {first.version.version, second.version.version} <= {
        line.split()[0] for line in lines[1:]
    }


def test_data_verify_finds_tampered_export(workspace, raw_helmet):
    """pitchside data verify --deep：导出的文件被改过时列出问题，退出码 1。"""
    result, _ = run_prepare()
    runner = CliRunner()
    ok = runner.invoke(cli, ["data", "verify", "helmet", "--deep"])
    assert ok.exit_code == 0 and "没有发现问题" in ok.stdout
    data_yaml = result.version.path / "export" / "yolo" / "data.yaml"
    data_yaml.write_text(data_yaml.read_text(encoding="utf-8") + "# 手改了一行\n", encoding="utf-8")
    # 不加 --deep 不查导出
    assert (
        runner.invoke(cli, ["data", "verify", "helmet", result.version.version[:6]]).exit_code == 0
    )
    bad = runner.invoke(cli, ["data", "verify", "helmet", "--deep"])
    assert bad.exit_code == 1
    assert "导出指纹" in bad.stdout and "核对没有通过" in bad.stderr


def test_data_verify_notices_changed_raw_data(workspace, raw_helmet):
    """原始数据在版本生成之后变了：--deep 会发现，提示重新生成版本。"""
    run_prepare()
    (workspace / "data" / "raw" / "helmet" / "notes.txt").write_text("新加的文件", encoding="utf-8")
    bad = CliRunner().invoke(cli, ["data", "verify", "helmet", "--deep"])
    assert bad.exit_code == 1 and "原始指纹" in bad.stdout


# ---------------------------------------------------------------- 冻结测试集
def test_freeze_from_keeps_the_old_test_set(workspace, raw_helmet, write_config):
    """冻结测试集：换了划分方法，新版本的测试集仍与指定版本完全一致（SRS FR-SPLIT-06）。"""
    first, _ = run_prepare()
    old_test = first.version.split().ids("test")
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
        f'split: {{method: random, freeze_from: "{first.version.version[:6]}"}}\n',  # 编号要加引号
    )
    second, _ = run_prepare()
    assert second.created and second.version.split().ids("test") == old_test
    assert second.version.info["split"]["frozen_from"] == first.version.version  # 记下完整的编号


def test_freeze_from_unknown_version_is_a_user_error(workspace, raw_helmet, write_config):
    """冻结测试集指定的版本不存在：报错，列出已有的版本。"""
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\nsplit: {freeze_from: abcdef}\n",
    )
    with pytest.raises(VersionNotFoundError):
        run_prepare()


# ---------------------------------------------------------------- D4：原始指纹使用文件哈希缓存
def test_second_prepare_reads_no_raw_file_again(workspace, raw_helmet, monkeypatch):
    """第二次 prepare：原始数据一个字节没变，原始指纹全部来自缓存，一个文件都不用重新读。"""
    import pitchside_ads.common.fingerprint as fingerprint

    run_prepare()
    calls = []
    real = fingerprint.hash_file
    monkeypatch.setattr(fingerprint, "hash_file", lambda path: calls.append(path) or real(path))
    second, _ = run_prepare()
    assert not second.created and calls == []
    assert (workspace / "cache" / "hashes.sqlite").is_file()


def test_changed_file_is_read_again(workspace, raw_helmet, monkeypatch):
    """只改了一张图：重新计算的只有这一张。"""
    import pitchside_ads.common.fingerprint as fingerprint

    run_prepare()
    image = workspace / "data" / "raw" / "helmet" / "JPEGImages" / raw_helmet[0].id
    image.write_bytes(image.read_bytes() + b"\0")
    calls = []
    real = fingerprint.hash_file
    monkeypatch.setattr(fingerprint, "hash_file", lambda path: calls.append(path) or real(path))
    run_prepare()  # 数据变了，会生成新版本；导出目录的文件当然要算，这里只看原始数据
    raw_calls = [p for p in calls if (workspace / "data" / "raw") in Path(p).parents]
    assert [p.name for p in raw_calls] == [image.name]


# ---------------------------------------------------------------- D4：两道质检关口
def write_dirty(workspace, write_config, extra=""):
    """在 raw_helmet 的基础上弄坏一张图、加一个越界的框，并写配置。"""
    raw = workspace / "data" / "raw" / "helmet"
    image = raw / "JPEGImages" / "site02" / "cam1_0001.jpg"
    data = image.read_bytes()
    # 截掉结尾：文件头完好，像素数据不全（读尺寸时发现不了）
    image.write_bytes(data[: len(data) - 40])
    xml = raw / "Annotations" / "site01" / "cam1_0003.xml"
    xml.write_text(
        xml.read_text(encoding="utf-8").replace("<xmax>12</xmax>", "<xmax>40</xmax>", 1),
        encoding="utf-8",
    )
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n" + extra,
    )
    return raw


def test_unhandled_errors_stop_before_a_version_is_made(workspace, raw_helmet, write_config):
    """坏图是错误，而 clean 段没有处理它：不生成版本；报告写进运行目录，列出问题。"""
    write_dirty(workspace, write_config)
    with pytest.raises(QualityError) as info:
        run_prepare()
    assert "前置质检" in info.value.message
    assert {i.code for i in info.value.report.issues} >= {"unreadable", "out_of_bounds"}
    assert list_versions("helmet") == []
    assert list((workspace / "runs" / "helmet" / "data").glob("*/report.json"))


def test_clean_rules_let_the_version_through(workspace, raw_helmet, write_config):
    """clean 段写明处理办法：坏图被丢弃、越界的框被裁剪；生成版本，原始数据一个字节没动。"""
    raw = write_dirty(
        workspace, write_config, "clean: {drop_sample: [unreadable], clip_box: [out_of_bounds]}\n"
    )
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in raw.rglob("*") if p.is_file()}
    result, _ = run_prepare()
    quality = result.version.info["quality"]
    assert result.created and quality["cleaned"] == 2 and quality["dropped_samples"] == 1
    assert "site02/cam1_0001.jpg" not in {s.id for s in result.version.samples()}
    assert before == {
        p: (p.stat().st_mtime_ns, p.stat().st_size) for p in raw.rglob("*") if p.is_file()
    }


def test_changing_clean_rules_makes_a_new_version(workspace, raw_helmet, write_config):
    """改了清洗规则：处理设置变了，生成新的版本，旧版本仍在，两者可以对比。"""
    write_dirty(
        workspace, write_config, "clean: {drop_sample: [unreadable], clip_box: [out_of_bounds]}\n"
    )
    first, _ = run_prepare()
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
        "clean: {drop_sample: [unreadable], drop_object: [out_of_bounds]}\n",
    )
    second, _ = run_prepare()
    assert second.version.version != first.version.version and len(list_versions("helmet")) == 2


# ---------------------------------------------------------------- pitchside data check
def test_data_check_lists_problems_with_suggestions(workspace, raw_helmet, write_config):
    """pitchside data check：列出每个问题的级别、位置和建议；有清洗处理不了的错误时退出码 1，不生成版本。"""
    write_dirty(workspace, write_config, "clean: {clip_box: [out_of_bounds]}\n")
    result = CliRunner().invoke(cli, ["data", "check", "helmet"])
    assert result.exit_code == 1
    assert "无法解码" in result.stdout and "裁剪框（会执行）" in result.stdout
    assert "前置质检发现了 1 个清洗处理不了的错误" in result.stderr
    assert list_versions("helmet") == []


def test_data_check_light_reads_no_image_content(workspace, raw_helmet, write_config, monkeypatch):
    """--light 只执行轻检查：不读任何图片的内容（只读文件头量尺寸），越界的框照样能发现。"""
    write_dirty(workspace, write_config)
    reads = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: reads.append(self) or real(self))
    result = CliRunner().invoke(cli, ["data", "check", "helmet", "--light"])
    assert result.exit_code == 0, result.output
    assert "超出图片" in result.stdout and "只执行了轻检查" in result.stdout
    assert [p for p in reads if p.suffix == ".jpg"] == []


def test_a_downloaded_split_is_kept(workspace, make_image):
    """自带 train、valid、test 的数据：按 data new 的初稿生成版本，一张图都没有换份。"""
    raw = workspace / "data" / "raw" / "rf"
    for i, part in enumerate(["train"] * 6 + ["valid"] * 2 + ["test"] * 2):
        make_image(raw / part / "images" / f"{i}.jpg", rect=(i, i, i + 20, i + 20))
        label = raw / part / "labels" / f"{i}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n", encoding="utf-8")
    (raw / "data.yaml").write_text("names: [helmet, head]\n", encoding="utf-8")
    new_dataset_config("rf", "yolo")
    with start_run("data", dataset="rf") as run:
        version = prepare(load_dataset_config("rf"), run=run).version
    own = {"train": "train", "valid": "val", "test": "test"}
    assignment = version.split().assignment
    assert len(assignment) == 10
    assert all(part == own[i.split("/")[0]] for i, part in assignment.items())

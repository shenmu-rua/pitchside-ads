"""转换服务与两条命令：pitchside data convert 读取 → 统一表示 → 写出；pitchside data new 生成配置初稿。"""

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.errors import ConfigError, NotRegisteredError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.convert.service import (
    convert_dataset,
    new_dataset_config,
    read_source,
)
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.data.core.manifest import read_manifest


def test_convert_writes_manifest_and_target(workspace, raw_voc):
    """转换写出样本清单和目标格式，并统计各状态、各类别的数量。"""
    result = convert_dataset(load_dataset_config("helmet"), "yolo")
    assert result.statuses == {"labeled": 3, "no_objects": 1, "unlabeled": 1}
    assert result.classes == {"helmet": 2, "head": 2}
    assert read_manifest(result.manifest) == raw_voc
    assert result.output == workspace / "data" / "processed" / "helmet" / "convert" / "yolo"
    assert READERS.get("yolo")(result.output).samples == raw_voc  # 写出的 YOLO 能原样读回


def test_convert_replaces_previous_output(workspace, raw_voc):
    """再转换一次：输出目录整体换新，上次留下的文件不会残留。"""
    first = convert_dataset(load_dataset_config("helmet"), "yolo")
    (first.output / "stale.txt").write_text("上次的", encoding="utf-8")
    second = convert_dataset(load_dataset_config("helmet"), "yolo")
    assert not (second.output / "stale.txt").exists()


def test_unknown_target_suggests_the_closest(workspace, raw_voc):
    """目标格式写错：提示最相近的名字，而且不会白读一遍数据（不写样本清单）。"""
    with pytest.raises(NotRegisteredError) as info:
        convert_dataset(load_dataset_config("helmet"), "yolov")
    assert "是不是想写 yolo" in info.value.hint
    assert not (workspace / "data" / "processed" / "helmet" / "manifest.jsonl").exists()


def test_missing_raw_directory_is_a_user_error(workspace, write_config):
    """原始数据目录不存在：说明在哪里，提示怎么办。"""
    write_config("helmet", "name: helmet\nsource: {format: voc, dir: nowhere}\nclasses: [helmet]\n")
    with pytest.raises(ConfigError, match="data/raw/nowhere"):
        convert_dataset(load_dataset_config("helmet"), "yolo")


def test_data_convert_command_records_a_run(workspace, raw_voc):
    """pitchside data convert：输出数量和位置，记录为一次 data 阶段的运行。"""
    result = CliRunner().invoke(cli, ["data", "convert", "helmet", "--to", "yolo"])
    assert result.exit_code == 0, result.output
    assert "已转换数据集 helmet：voc → yolo" in result.stdout
    assert "样本 5 张：已标注 3，无目标 1，未标注 1" in result.stdout
    [record] = (workspace / "runs" / "helmet" / "data").glob("*/run.json")
    summary = read_json(record)["summary"]
    assert summary["action"] == "convert" and summary["samples"] == 5


def test_wrong_format_in_config_shows_a_hint(workspace, raw_voc, write_config):
    """配置里把格式写成 vocc：显示错误和“是不是想写 voc”，退出码 1。"""
    write_config(
        "helmet", "name: helmet\nsource: {format: vocc, dir: helmet}\nclasses: [helmet, head]\n"
    )
    result = CliRunner().invoke(cli, ["data", "convert", "helmet", "--to", "yolo"])
    assert result.exit_code == 1
    assert "是不是想写 voc" in result.stderr


def test_scattered_images_are_gathered(workspace, lay_out, write_config):
    """图片散在各处时，按身份整理进一个目录：用硬链接，原始数据不动；转换照常进行。"""
    raw = workspace / "data" / "raw" / "helmet"
    lay_out(raw, "{p}/images/a.jpg", "{p}/labels/a.txt", "0 0.5 0.5 0.25 0.25\n")
    (raw / "data.yaml").write_text("names: [helmet]\n", encoding="utf-8")
    write_config("helmet", "name: helmet\nsource: {format: yolo, dir: helmet}\nclasses: [helmet]\n")
    cfg = load_dataset_config("helmet")
    source = read_source(cfg)
    assert source.images == workspace / "data" / "processed" / "helmet" / "source"
    assert (source.images / "train/a.jpg").samefile(raw / "train/images/a.jpg")
    output = convert_dataset(cfg, "voc").output
    assert READERS.get("voc")(output).samples == source.samples


# ---------------------------------------------------------------- pitchside data new
def test_new_config_takes_classes_from_raw_data(workspace, demo_dataset):
    """原始数据已就位：从数据里统计类别表（目标数从多到少，同样多的按名字），生成的配置能直接读取。"""
    images, samples = demo_dataset
    WRITERS.get("voc")(
        samples, workspace / "data" / "raw" / "helmet", classes=("helmet", "head"), images=images
    )
    result = new_dataset_config("helmet", "voc")
    assert result.created and result.classes == ["head", "helmet"]  # 各 2 个，按名字排
    assert load_dataset_config("helmet").classes == ("head", "helmet")


def test_new_config_never_overwrites(workspace, raw_voc):
    """配置已经存在：一个字都不改。"""
    path = workspace / "configs" / "datasets" / "helmet.yaml"
    before = path.read_text(encoding="utf-8")
    assert new_dataset_config("helmet", "yolo").created is False
    assert path.read_text(encoding="utf-8") == before


def test_new_config_without_raw_data_must_be_filled_in(workspace):
    """原始数据还没就位：类别表留空并说明，读取时会提示必须填写。"""
    result = new_dataset_config("helmet", "voc", source="helmet/voc")
    assert result.created and result.classes == []
    assert "dir: helmet/voc" in result.path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="classes"):
        load_dataset_config("helmet")


def test_new_config_unknown_format_suggests(workspace):
    """格式写错：提示最相近的名字，不生成文件。"""
    with pytest.raises(NotRegisteredError, match="labelm"):
        new_dataset_config("helmet", "labelm")
    assert not (workspace / "configs" / "datasets" / "helmet.yaml").exists()


def test_data_new_before_and_after_the_data_arrives(workspace, lay_out):
    """数据还没放：说清放哪里、下一步做什么；再执行一次不改动；放好以后删掉初稿重来，类别自动统计。"""
    command = ["data", "new", "helmet", "--format", "yolo"]
    first = CliRunner().invoke(cli, command)
    assert first.exit_code == 0 and "已生成配置初稿：configs/datasets/helmet.yaml" in first.stdout
    assert "data/raw/helmet/（里面怎么摆都可以）" in first.stdout
    assert "配置已存在，没有改动" in CliRunner().invoke(cli, command).stdout
    raw = workspace / "data" / "raw" / "helmet"
    lay_out(raw, "{p}/images/a.jpg", "{p}/labels/a.txt", "0 0.5 0.5 0.25 0.25\n")
    (raw / "data.yaml").write_text("names: [helmet]\n", encoding="utf-8")
    (workspace / "configs" / "datasets" / "helmet.yaml").unlink()
    assert "统计出 1 个类别：helmet" in CliRunner().invoke(cli, command).stdout


def test_task_goes_from_the_labels_to_the_output(workspace, make_image, task_objects):
    """完整流程：data new 猜出 obb 写进配置，convert 按它写出四个角；VOC 装不下，说明没写出什么。"""
    raw = workspace / "data" / "raw" / "ship"
    make_image(raw / "train" / "images" / "a.jpg", size=(64, 48))
    (raw / "train" / "labels").mkdir()
    corners = "0 0.3125 0.10416667 0.46875 0.3125 0.3125 0.52083333 0.15625 0.3125\n"
    (raw / "train" / "labels" / "a.txt").write_text(corners, encoding="utf-8")
    (raw / "data.yaml").write_text("names: [a]\n", encoding="utf-8")
    new_dataset_config("ship", "yolo")
    cfg = load_dataset_config("ship")
    assert cfg.task == "obb"
    result = convert_dataset(cfg, "yolo")
    assert result.notes == []
    assert READERS.get("yolo")(result.output).samples[0].objects == (task_objects["obb"],)
    assert "1 个目标" in convert_dataset(cfg, "voc").notes[0]


def test_new_config_keeps_the_split_that_came_with_the_data(workspace, lay_out):
    """数据自带 train、valid：初稿写上沿用它，确认后就能用；没有自带划分的数据，初稿里没有 split。"""
    raw = workspace / "data" / "raw"
    lay_out(raw / "rf", "{p}/images/a.jpg", "{p}/labels/a.txt", "0 0.5 0.5 0.5 0.5\n")
    (raw / "rf" / "classes.txt").write_text("helmet\n", encoding="utf-8")
    new_dataset_config("rf", "yolo")
    assert load_dataset_config("rf").split.method == "preset"
    lay_out(raw / "flat", "{p}.jpg", "{p}.txt", "0 0.5 0.5 0.5 0.5\n")
    (raw / "flat" / "classes.txt").write_text("helmet\n", encoding="utf-8")
    assert "split:" not in new_dataset_config("flat", "yolo").path.read_text(encoding="utf-8")

"""分层指纹与数据集版本：每一层回答一个问题；内容不变指纹不变，任何改动都会被发现。"""

import pytest

from pitchside_ads.data.core.fingerprints import (
    dataset_fingerprint,
    processed_fingerprint,
    raw_fingerprint,
    split_fingerprint,
)
from pitchside_ads.data.core.model import Box, Obj, Sample, Split
from pitchside_ads.data.core.version import (
    VersionNotFoundError,
    find_version,
    list_versions,
    verify_version,
    write_version,
)


# ---------------------------------------------------------------- 分层指纹
def test_raw_fingerprint_changes_when_one_image_changes(demo_dataset):
    """修改任一张原始图片，原始指纹就变（SRS FR-SPLIT-09 的验收要点）。"""
    images, _ = demo_dataset
    before = raw_fingerprint(images)
    image = images / "site01" / "cam1_0001.jpg"
    image.write_bytes(image.read_bytes() + b"\0")
    assert raw_fingerprint(images) != before


def test_dataset_fingerprint_looks_at_samples_not_order(demo_dataset):
    """数据集指纹与样本的先后顺序无关；改一个框就变。"""
    _, samples = demo_dataset
    assert dataset_fingerprint(samples) == dataset_fingerprint(list(reversed(samples)))
    moved = [
        Sample(samples[0].id, 64, 48, "labeled", (Obj("helmet", Box(11, 5, 30, 20.5)),)),
        *samples[1:],
    ]
    assert dataset_fingerprint(moved) != dataset_fingerprint(samples)


def test_split_fingerprint_only_looks_at_assignment():
    """划分指纹只看分法：方法和参数不同、分法相同，就是同一个划分。"""
    a = Split("hash", {"ratios": [0.8, 0.1, 0.1]}, {"a.jpg": "train", "b.jpg": "test"})
    b = Split("random", {"seed": 3}, {"b.jpg": "test", "a.jpg": "train"})
    c = Split("hash", {}, {"a.jpg": "test", "b.jpg": "train"})
    assert split_fingerprint(a) == split_fingerprint(b) != split_fingerprint(c)


def test_processed_fingerprint_changes_with_settings_or_logic():
    """处理指纹：原始数据、设置、处理逻辑的版本号，任何一个变了，指纹就变。"""
    base = processed_fingerprint("fp1:sha256:aa", {"split": {"method": "hash"}}, 1)
    assert processed_fingerprint("fp1:sha256:aa", {"split": {"method": "hash"}}, 1) == base
    assert processed_fingerprint("fp1:sha256:bb", {"split": {"method": "hash"}}, 1) != base
    assert processed_fingerprint("fp1:sha256:aa", {"split": {"method": "group"}}, 1) != base
    assert processed_fingerprint("fp1:sha256:aa", {"split": {"method": "hash"}}, 2) != base


# ---------------------------------------------------------------- 数据集版本
PROCESSED = "fp1:sha256:" + "3f9a1c2b7e4d" + "0" * 52


def make_version(samples, processed=PROCESSED, calls=None):
    """用演示样本生成一个版本：全部进 train，导出目录里放一个文件。"""
    split = Split("manual", {}, {s.id: "train" for s in samples})

    def build_export(out):
        if calls is not None:
            calls.append(out)
        (out / "yolo").mkdir(parents=True)
        (out / "yolo" / "data.yaml").write_text("nc: 2\n", encoding="utf-8")

    info = {"fingerprints": {"raw": "fp1:sha256:aa"}, "counts": {}}
    return write_version(
        "helmet", processed, samples=samples, split=split, info=info, build_export=build_export
    )


def test_write_version_creates_a_complete_directory(workspace, demo_dataset):
    """版本目录名是处理指纹的前 12 位，里面有来历、样本清单、划分和导出；dataset.json 补齐四个指纹。"""
    _, samples = demo_dataset
    version, created = make_version(samples)
    assert created and version.version == "3f9a1c2b7e4d"
    assert version.path == workspace / "data" / "processed" / "helmet" / "3f9a1c2b7e4d"
    assert sorted(p.name for p in version.path.iterdir()) == [
        "dataset.json",
        "export",
        "manifest.jsonl",
        "split.json",
    ]
    assert set(version.info["fingerprints"]) == {"raw", "dataset", "split", "processed", "export"}
    assert version.samples() == samples


def test_same_processed_fingerprint_is_reused(workspace, demo_dataset):
    """同一个处理指纹的版本已经存在：直接复用，不再生成导出。"""
    _, samples = demo_dataset
    calls = []
    make_version(samples, calls=calls)
    _, created = make_version(samples, calls=calls)
    assert not created and len(calls) == 1


def test_failure_leaves_no_half_version(workspace, demo_dataset):
    """导出中途出错：不留下版本目录，也不留下临时目录。"""
    _, samples = demo_dataset
    split = Split("manual", {}, {s.id: "train" for s in samples})

    def broken(out):
        raise RuntimeError("导出失败")

    with pytest.raises(RuntimeError):
        write_version(
            "helmet", PROCESSED, samples=samples, split=split, info={}, build_export=broken
        )
    assert list((workspace / "data" / "processed" / "helmet").iterdir()) == []


def test_find_version_by_prefix(workspace, demo_dataset):
    """按编号的前几位找到版本；找不到时列出已有的版本。"""
    _, samples = demo_dataset
    make_version(samples)
    assert find_version("helmet", "3f9a").version == "3f9a1c2b7e4d"
    assert [v.version for v in list_versions("helmet")] == ["3f9a1c2b7e4d"]
    with pytest.raises(VersionNotFoundError) as info:
        find_version("helmet", "abcd")
    assert "3f9a1c2b7e4d" in info.value.hint


def test_verify_finds_tampering(workspace, demo_dataset):
    """核对版本：改了样本清单，平时的核对就能发现；改了导出的文件，加 deep 才逐个文件发现。"""
    _, samples = demo_dataset
    version, _ = make_version(samples)
    assert verify_version(version, deep=True) == []
    (version.path / "export" / "yolo" / "data.yaml").write_text("nc: 3\n", encoding="utf-8")
    assert verify_version(version) == []
    assert any("导出指纹" in p for p in verify_version(version, deep=True))
    manifest = version.path / "manifest.jsonl"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("10.25", "11.25"), encoding="utf-8"
    )
    assert any("数据集指纹" in p for p in verify_version(version))

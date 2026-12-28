"""样本清单：按样本身份排序，同样的数据写出逐字节相同的文件，读回完全一致。"""

import pytest

from pitchside_ads.data.core.manifest import read_manifest, read_split, write_manifest, write_split
from pitchside_ads.data.core.model import Box, Obj, Sample, Split

SAMPLES = [
    Sample("site02/b.jpg", 64, 48, "no_objects"),
    Sample("site01/a.jpg", 64, 48, "labeled", (Obj("helmet", Box(1, 2, 30, 20)),)),
    Sample("site01/c.jpg", 48, 64, "unlabeled"),
]


def test_manifest_is_sorted_and_reads_back(tmp_path):
    """写出时按样本身份排序；读回的样本与写入的完全一致。"""
    path = tmp_path / "manifest.jsonl"
    assert write_manifest(path, SAMPLES) == 3
    back = read_manifest(path)
    assert [s.id for s in back] == ["site01/a.jpg", "site01/c.jpg", "site02/b.jpg"]
    assert sorted(back, key=lambda s: s.id) == sorted(SAMPLES, key=lambda s: s.id)


def test_same_samples_give_identical_bytes(tmp_path):
    """样本的先后顺序不同，写出的文件也逐字节相同。"""
    write_manifest(tmp_path / "a.jsonl", SAMPLES)
    write_manifest(tmp_path / "b.jsonl", list(reversed(SAMPLES)))
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_duplicate_ids_are_rejected(tmp_path):
    """两个样本身份相同：报错，不写文件。"""
    with pytest.raises(ValueError, match="样本身份重复"):
        write_manifest(tmp_path / "m.jsonl", [SAMPLES[0], SAMPLES[0]])
    assert not (tmp_path / "m.jsonl").exists()


def test_split_file_round_trips(tmp_path):
    """划分写成 split.json，读回完全一致；同样的划分写出逐字节相同的文件。"""
    split = Split("hash", {"ratios": [0.8, 0.1, 0.1]}, {"b.jpg": "test", "a.jpg": "train"})
    write_split(tmp_path / "a.json", split)
    write_split(
        tmp_path / "b.json",
        Split("hash", {"ratios": [0.8, 0.1, 0.1]}, {"a.jpg": "train", "b.jpg": "test"}),
    )
    assert read_split(tmp_path / "a.json") == split
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()

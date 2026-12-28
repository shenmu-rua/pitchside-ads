"""通用指纹：内容相同指纹相同，内容变一点指纹就完全不同；指纹带方案版本。"""

import hashlib
import os
from pathlib import Path

import pytest

from pitchside_ads.common.fingerprint import (
    HashCache,
    canonical_json,
    fingerprint_folder,
    fingerprint_of,
    hash_file,
    short_id,
)


def test_key_order_does_not_matter():
    """字典里键的先后顺序不影响指纹：规范 JSON 把键排好序。"""
    assert fingerprint_of({"b": 1, "a": [1, 2]}) == fingerprint_of({"a": [1, 2], "b": 1})
    assert canonical_json({"b": 1, "a": "安全帽"}) == '{"a":"安全帽","b":1}'


def test_any_change_changes_the_fingerprint():
    """内容变一点（一个数字、一个字），指纹就完全不同。"""
    base = fingerprint_of({"ratios": [0.8, 0.1, 0.1]})
    assert fingerprint_of({"ratios": [0.7, 0.2, 0.1]}) != base
    assert fingerprint_of({"ratios": (0.8, 0.1, 0.1)}) == base  # 元组和列表写出来一样


def test_fingerprint_carries_scheme():
    """指纹写成“方案:算法:哈希”，以后换算法时新旧指纹不会被混在一起比较。"""
    fp = fingerprint_of([1, 2, 3])
    assert fp.startswith("fp1:sha256:") and len(fp) == len("fp1:sha256:") + 64
    assert short_id(fp) == fp.split(":")[2][:12]
    with pytest.raises(ValueError):
        short_id("fp2:md5:abc")


def test_hash_file_reads_in_chunks(tmp_path):
    """文件哈希只看内容：同样内容的两个文件哈希相同，改一个字节就不同。"""
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"x" * 3_000_000)  # 比一次读取的块大，验证分块读取
    b.write_bytes(b"x" * 3_000_000)
    assert hash_file(a) == hash_file(b)
    b.write_bytes(b"x" * 2_999_999 + b"y")
    assert hash_file(a) != hash_file(b)


def test_paths_are_written_with_forward_slashes():
    """路径写成正斜杠的字符串：Windows 和 Linux 上算出同样的指纹。"""
    assert canonical_json({"p": Path("data") / "raw"}) == '{"p":"data/raw"}'


def test_folder_fingerprint_sees_content_names_and_additions(tmp_path):
    """目录指纹：改内容、改名、多一个文件，指纹都会变；目录不存在时当作空目录。"""
    (tmp_path / "d" / "sub").mkdir(parents=True)
    (tmp_path / "d" / "sub" / "a.txt").write_text("1", encoding="utf-8")
    base = fingerprint_folder(tmp_path / "d")
    (tmp_path / "d" / "sub" / "a.txt").write_text("2", encoding="utf-8")
    changed = fingerprint_folder(tmp_path / "d")
    (tmp_path / "d" / "sub" / "a.txt").rename(tmp_path / "d" / "sub" / "b.txt")
    renamed = fingerprint_folder(tmp_path / "d")
    assert len({base, changed, renamed}) == 3
    assert fingerprint_folder(tmp_path / "missing") == fingerprint_of([])


# ---------------------------------------------------------------- D4：文件哈希缓存
def test_hash_cache_reuses_unchanged_files(tmp_path):
    """第二次要同一个文件的哈希：大小和修改时间都没变，直接用缓存，不再读文件。"""
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x" * 1000)
    with HashCache(tmp_path / "cache.sqlite") as cache:
        first = cache.hash(f)
        assert cache.hash(f) == first == hash_file(f)
        assert (cache.misses, cache.hits) == (1, 1)


def test_hash_cache_notices_changes(tmp_path):
    """文件改了（大小或修改时间变了）：重新计算，得到新的哈希。"""
    f = tmp_path / "a.jpg"
    f.write_bytes(b"old")
    with HashCache(tmp_path / "cache.sqlite") as cache:
        old = cache.hash(f)
        f.write_bytes(b"new!")
        assert cache.hash(f) != old
        f.write_bytes(b"NEW!")  # 大小不变，修改时间变了
        os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 1_000_000))
        assert cache.hash(f) == hash_file(f)
        assert cache.misses == 3


def test_hash_cache_survives_between_runs(tmp_path):
    """缓存存在文件里：下一次运行（新的 HashCache）照样命中；删掉缓存文件只会变慢，结果不变。"""
    (tmp_path / "d").mkdir()
    for i in range(3):
        (tmp_path / "d" / f"{i}.jpg").write_bytes(bytes([i]) * 10)
    with HashCache(tmp_path / "c.sqlite") as cache:
        fp = fingerprint_folder(tmp_path / "d", cache)
    with HashCache(tmp_path / "c.sqlite") as cache:
        assert fingerprint_folder(tmp_path / "d", cache) == fp == fingerprint_folder(tmp_path / "d")
        assert (cache.hits, cache.misses) == (3, 0)
    (tmp_path / "c.sqlite").unlink()
    with HashCache(tmp_path / "c.sqlite") as cache:
        assert fingerprint_folder(tmp_path / "d", cache) == fp


def test_hash_file_can_use_md5(tmp_path):
    """文件哈希可以换算法：模型说明里的权重校验值用 md5。"""
    f = tmp_path / "w.pt"
    f.write_bytes(b"weights")
    assert hash_file(f, "md5") == hashlib.md5(b"weights").hexdigest()

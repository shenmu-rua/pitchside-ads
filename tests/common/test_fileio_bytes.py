"""二进制文件的原子写入（D9 Web 端保存上传的图片时加入）。"""

import pytest

from pitchside_ads.common import fileio
from pitchside_ads.common.fileio import atomic_write_bytes


def test_writes_bytes_as_is_and_creates_parents(tmp_path):
    """内容原样写入（不改换行），父目录自动创建。"""
    target = tmp_path / "a" / "b" / "img.jpg"
    atomic_write_bytes(target, b"\xff\xd8\r\n\x00")
    assert target.read_bytes() == b"\xff\xd8\r\n\x00"
    assert [p.name for p in target.parent.iterdir()] == ["img.jpg"]  # 没有留下临时文件


def test_failure_keeps_old_file_and_leaves_no_temp(tmp_path, monkeypatch):
    """替换这一步失败时，旧文件原封不动，临时文件被清理。"""
    target = tmp_path / "img.jpg"
    target.write_bytes(b"old")

    def broken_replace(self, other):
        raise OSError("disk full")

    monkeypatch.setattr(fileio.Path, "replace", broken_replace)
    with pytest.raises(OSError):
        atomic_write_bytes(target, b"new")
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["img.jpg"]

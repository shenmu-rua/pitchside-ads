"""文件读写：原子写入、JSON、JSON Lines、CSV、严格 YAML。"""

import json
import os
import threading
from datetime import datetime
from pathlib import Path

import pytest

from pitchside_ads.common import fileio
from pitchside_ads.common.errors import ConfigError, FileFormatError


# ---------------------------------------------------------------- 原子写入
def test_atomic_write_creates_parents_and_leaves_no_tmp(tmp_path):
    """原子写入：父目录不存在时自动创建，写完不留下临时文件。"""
    target = tmp_path / "a" / "b" / "x.txt"
    fileio.atomic_write_text(target, "你好\n")
    assert target.read_text(encoding="utf-8") == "你好\n"
    assert [p.name for p in target.parent.iterdir()] == ["x.txt"]  # 没有残留的临时文件


def test_atomic_write_keeps_old_file_when_interrupted(tmp_path, monkeypatch):
    """替换那一步失败了：旧文件原封不动，临时文件被清理。"""
    target = tmp_path / "record.json"
    target.write_text("旧内容", encoding="utf-8")

    def boom(src, dst):
        raise OSError("模拟断电")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fileio.atomic_write_text(target, "新内容")
    assert target.read_text(encoding="utf-8") == "旧内容"
    assert [p.name for p in tmp_path.iterdir()] == ["record.json"]


# ---------------------------------------------------------------- JSON
def test_json_round_trip_with_chinese_path_and_time(tmp_path):
    """JSON 读写往返：中文不转义，路径写成正斜杠字符串，时间写成 ISO 格式。"""
    data = {"名称": "安全帽", "dir": Path("runs") / "a", "at": datetime(2026, 12, 14, 10, 0, 0)}
    fileio.write_json(tmp_path / "a.json", data)
    text = (tmp_path / "a.json").read_text(encoding="utf-8")
    assert "安全帽" in text  # 中文不转义成 \\u5b89
    assert fileio.read_json(tmp_path / "a.json") == {
        "名称": "安全帽",
        "dir": "runs/a",
        "at": "2026-12-14T10:00:00",
    }


def test_read_json_reports_broken_file(tmp_path):
    """JSON 文件坏了：报 FileFormatError，信息里带文件名。"""
    (tmp_path / "bad.json").write_text('{"a": 1,\n', encoding="utf-8")
    with pytest.raises(FileFormatError) as info:
        fileio.read_json(tmp_path / "bad.json")
    assert "bad.json" in info.value.message


# ---------------------------------------------------------------- JSON Lines
def test_jsonl_append_and_read(tmp_path):
    """JSON Lines 一行一条，追加之后按顺序读回。"""
    path = tmp_path / "events.jsonl"
    fileio.append_jsonl(path, {"name": "读取", "seconds": 0.5})
    fileio.append_jsonl(path, {"name": "写出", "seconds": 0.25})
    assert fileio.read_jsonl(path) == [
        {"name": "读取", "seconds": 0.5},
        {"name": "写出", "seconds": 0.25},
    ]


def test_threads_append_without_losing_lines(tmp_path):
    """几个线程同时往一个文件追加（D8 流水线的计时）：一行不少，每一行都是完整的 JSON。"""
    path = tmp_path / "perf.jsonl"

    def work(who):
        for i in range(200):
            fileio.append_jsonl(path, {"who": who, "i": i, "note": "计时" * 20})

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = [(n, i) for n in range(8) for i in range(200)]
    assert sorted((r["who"], r["i"]) for r in records) == expected


def test_jsonl_missing_file_is_empty(tmp_path):
    """JSON Lines 文件不存在：读出空列表，不报错。"""
    assert fileio.read_jsonl(tmp_path / "none.jsonl") == []


def test_jsonl_skips_incomplete_last_line(tmp_path):
    """最后一行写到一半就崩溃了：跳过它，前面的记录照常读出。"""
    path = tmp_path / "h.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": ', encoding="utf-8")
    assert fileio.read_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_jsonl_broken_middle_line_is_an_error(tmp_path):
    """中间某一行坏了，说明文件被改坏：报错。"""
    path = tmp_path / "h.jsonl"
    path.write_text('{"a": 1}\n这不是 JSON\n{"a": 3}\n', encoding="utf-8")
    with pytest.raises(FileFormatError):
        fileio.read_jsonl(path)


# ---------------------------------------------------------------- CSV
def test_csv_has_one_bom_and_reads_back(tmp_path):
    """CSV 文件开头有且只有一个 BOM，多次追加后能正确读回。"""
    path = tmp_path / "metrics.csv"
    fileio.append_csv_row(path, {"epoch": 1, "loss": 0.9})
    fileio.append_csv_row(path, {"epoch": 2, "loss": 0.7})
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # 文件开头有 BOM
    assert raw.count(b"\xef\xbb\xbf") == 1  # 而且只有一个
    assert fileio.read_csv(path) == [{"epoch": "1", "loss": "0.9"}, {"epoch": "2", "loss": "0.7"}]


def test_csv_rejects_mismatched_keys(tmp_path):
    """追加的行和表头的列不一致：报错，不写进去。"""
    path = tmp_path / "m.csv"
    fileio.append_csv_row(path, {"epoch": 1, "loss": 0.9})
    with pytest.raises(ValueError):
        fileio.append_csv_row(path, {"epoch": 2, "acc": 0.5})


# ---------------------------------------------------------------- YAML
def write(tmp_path, text):
    """把一段文本写成临时目录里的 c.yaml，返回它的路径。"""
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_yaml_12_rules(tmp_path):
    """1e-3 是小数；no、yes 是字符串；只有 true / false 是布尔值。"""
    data = fileio.read_yaml(write(tmp_path, "lr: 1e-3\nanswer: no\nok: yes\nflag: true\n"))
    assert data == {"lr": 0.001, "answer": "no", "ok": "yes", "flag": True}


def test_yaml_duplicate_key_is_an_error(tmp_path):
    """YAML 里出现重复的键：报 ConfigError，指出第二次出现在第几行。"""
    with pytest.raises(ConfigError) as info:
        fileio.read_yaml(write(tmp_path, "a: 1\nb: 2\na: 3\n"))
    assert "重复" in info.value.message
    assert "第 3 行" in info.value.message  # 指出第二次出现的位置


def test_yaml_empty_file_is_empty_dict(tmp_path):
    """空的 YAML（只有注释）读成空字典。"""
    assert fileio.read_yaml(write(tmp_path, "# 只有注释\n")) == {}


def test_yaml_top_level_must_be_mapping(tmp_path):
    """YAML 顶层不是映射（比如是列表）：报 ConfigError。"""
    with pytest.raises(ConfigError):
        fileio.read_yaml(write(tmp_path, "- a\n- b\n"))


def test_yaml_syntax_error_has_location(tmp_path):
    """YAML 语法错误：报 ConfigError，信息里带文件名。"""
    with pytest.raises(ConfigError) as info:
        fileio.read_yaml(write(tmp_path, "a: [1, 2\nb: 3\n"))
    assert "c.yaml" in info.value.message


def test_write_yaml_round_trip(tmp_path):
    """写 YAML 时带文件头注释；中文、像数字的字符串、路径都能原样读回。"""
    data = {"名称": "安全帽", "lr_text": "1e-3", "lr": 0.001, "dir": Path("runs") / "a"}
    path = tmp_path / "out.yaml"
    fileio.write_yaml(path, data, header="由程序生成，请勿手改")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# 由程序生成，请勿手改")
    assert "安全帽" in text
    assert fileio.read_yaml(path) == {
        "名称": "安全帽",
        "lr_text": "1e-3",
        "lr": 0.001,
        "dir": "runs/a",
    }


def test_write_jsonl_writes_whole_file_atomically(tmp_path):
    """write_jsonl 一次写出整份文件：再写一次是替换，不是追加；返回条数。"""
    path = tmp_path / "m.jsonl"
    assert fileio.write_jsonl(path, [{"id": "b"}, {"id": "a", "名称": "安全帽"}]) == 2
    assert fileio.write_jsonl(path, [{"id": "c"}]) == 1
    assert fileio.read_jsonl(path) == [{"id": "c"}]
    assert [p.name for p in tmp_path.iterdir()] == ["m.jsonl"]  # 没有残留的临时文件


def test_link_or_copy_prefers_hard_link(tmp_path):
    """同一个分区上建硬链接：还是同一个文件（编号相同），不占第二份空间。"""
    src = tmp_path / "a.jpg"
    src.write_bytes(b"img")
    assert fileio.link_or_copy(src, tmp_path / "out" / "a.jpg") is True
    assert (tmp_path / "out" / "a.jpg").stat().st_ino == src.stat().st_ino


def test_link_or_copy_falls_back_to_copy(tmp_path, monkeypatch):
    """建不了硬链接（比如跨分区）时退回到复制，内容相同。"""
    src = tmp_path / "a.jpg"
    src.write_bytes(b"img")

    def refuse(self, target):
        raise OSError("跨分区，不能建硬链接")

    monkeypatch.setattr(type(src), "hardlink_to", refuse)
    assert fileio.link_or_copy(src, tmp_path / "b.jpg") is False
    assert (tmp_path / "b.jpg").read_bytes() == b"img"


def test_replace_dir_swaps_whole_directory(tmp_path):
    """replace_dir 整体替换：旧目录里多出来的文件不会残留，也不留下临时目录。"""
    dst = tmp_path / "yolo"
    (dst / "labels").mkdir(parents=True)
    (dst / "labels" / "stale.txt").write_text("旧的", encoding="utf-8")
    new = tmp_path / ".yolo.tmp"
    new.mkdir()
    (new / "classes.txt").write_text("helmet\n", encoding="utf-8")
    fileio.replace_dir(new, dst)
    assert sorted(p.name for p in dst.iterdir()) == ["classes.txt"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["yolo"]


def test_iter_jsonl_yields_one_record_at_a_time(tmp_path):
    """iter_jsonl 是生成器：逐条产出；最后一行不完整时跳过，规则与 read_jsonl 相同。"""
    import types

    path = tmp_path / "m.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3', encoding="utf-8")
    records = fileio.iter_jsonl(path)
    assert isinstance(records, types.GeneratorType)
    assert next(records) == {"a": 1}
    assert list(records) == [{"a": 2}]
    assert list(fileio.iter_jsonl(tmp_path / "none.jsonl")) == []


def test_link_tree_makes_a_cheap_copy(tmp_path):
    """link_tree：每个文件硬链接到副本里；往副本里新增文件不影响原目录。"""
    src = tmp_path / "src"
    (src / "labels").mkdir(parents=True)
    (src / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (src / "data.yaml").write_text("nc: 2\n", encoding="utf-8")
    assert fileio.link_tree(src, tmp_path / "copy") == 2
    assert (tmp_path / "copy" / "labels" / "a.txt").stat().st_ino == (
        src / "labels" / "a.txt"
    ).stat().st_ino
    (tmp_path / "copy" / "labels" / "a.cache").write_text("框架写的缓存", encoding="utf-8")
    assert not (src / "labels" / "a.cache").exists()

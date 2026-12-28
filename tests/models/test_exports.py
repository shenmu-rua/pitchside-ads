"""导出记录：写进模型说明；同一个文件重新导出时替换；按格式找最近的；核对文件 md5。"""

import pytest

from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.catalog import (
    ExportNotFoundError,
    add_export,
    find_export,
    find_model,
    verify_export_file,
)


def record(entry, name, content=b"onnx", fmt="onnx"):
    path = entry.dir / "exports" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content)
    return {
        "format": fmt,
        "file": f"exports/{name}",
        "md5": hash_file(path, "md5"),
        "params": {"imgsz": 320},
    }


def test_exports_are_recorded_in_the_model_card(make_model):
    """导出记录写进模型说明；同一个文件重新导出，替换原来那条；按格式找时取最近导出的。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    add_export(entry, record(entry, "a-320.onnx"))
    add_export(entry, record(entry, "a-640.onnx"))
    add_export(entry, record(entry, "a-320.onnx", b"again"))
    entry = find_model(entry.card.ref)
    assert [r["file"] for r in entry.card.exports] == ["exports/a-640.onnx", "exports/a-320.onnx"]
    assert find_export(entry, "onnx")["file"] == "exports/a-320.onnx"
    assert find_export(entry, "onnx", "exports/a-640.onnx")["params"] == {"imgsz": 320}
    with pytest.raises(ExportNotFoundError) as info:
        find_export(entry, "tensorrt")
    assert "tensorrt" in info.value.hint


def test_verify_export_file_notices_a_replaced_file(make_model):
    """导出文件被替换：md5 对不上。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    item = record(entry, "a-320.onnx")
    assert verify_export_file(entry, item) == []
    (entry.dir / item["file"]).write_bytes(b"other")
    assert "被替换过" in verify_export_file(entry, item)[0]

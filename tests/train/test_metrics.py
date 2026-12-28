"""每轮指标 metrics.csv：固定的列、带 BOM、缺的列留空；能读回来找最好的一轮。"""

import pytest

from pitchside_ads.train.metrics import COLUMNS, append_epoch, best_epoch, read_metrics


def test_metrics_csv_has_fixed_columns_and_bom(tmp_path):
    """列的顺序固定；文件以 BOM 开头，Excel 直接打开不乱码；多出的键忽略，缺的列留空。"""
    path = tmp_path / "metrics.csv"
    append_epoch(path, {"epoch": 1, "box_loss": 1.9123456789, "mAP50": 0.3, "framework_only": 7})
    append_epoch(path, {"epoch": 2, "box_loss": 1.6, "mAP50": 0.5, "mAP50-95": 0.27})
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert raw.decode("utf-8-sig").splitlines()[0] == ",".join(COLUMNS)
    rows = read_metrics(path)
    assert rows[0]["box_loss"] == pytest.approx(1.912346) and rows[0]["mAP50-95"] is None


def test_best_epoch(tmp_path):
    """按指标找出最好的一轮；没有这个指标的行不参与。"""
    path = tmp_path / "metrics.csv"
    for epoch, score in ((1, 0.2), (2, 0.35), (3, 0.31)):
        append_epoch(path, {"epoch": epoch, "mAP50-95": score})
    assert best_epoch(read_metrics(path))["epoch"] == 2
    assert best_epoch([]) is None


def test_epoch_is_required(tmp_path):
    """每一行必须有 epoch：没有说明训练器写错了。"""
    with pytest.raises(ValueError):
        append_epoch(tmp_path / "metrics.csv", {"mAP50": 0.3})

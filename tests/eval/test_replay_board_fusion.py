"""仅合成像素、计数与伪验证记录。无需权重。"""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import replay_board_fusion

    return replay_board_fusion


def test_mirror_before_threshold_and_two_sided_geometry(tool, monkeypatch):
    mask = np.zeros((280, 850), np.uint8)
    strip = np.array([[0, 15], [0, 50], [320, 130], [320, 95]], np.int32)
    cv2.fillPoly(mask, [strip], 1)
    mask |= mask[:, ::-1].copy()
    expected = mask.copy()
    mask[210:245, :320] = 1
    cv2.fillPoly(mask, [strip + np.array([360, 80], dtype=np.int32)], 1)
    truth = mask == 1
    np.testing.assert_array_equal(tool._side(truth), expected == 1)
    image = np.zeros((*truth.shape, 3), np.uint8)
    image[:, 0, 0] = 1
    rgb, reverse = image, image[:, ::-1]
    t = mask.astype(np.float32) * 0.25
    e = mask.astype(np.float32) * 0.35
    f = np.zeros_like(t)
    f[:, :325] = 0.75
    calls = []

    def predict(net, pixels, imgsz, device):
        calls.append(net)
        assert imgsz == 960 and device == "cpu"
        if np.array_equal(pixels, rgb):
            return t if net == "T" else e
        np.testing.assert_array_equal(pixels, reverse)
        assert net == "T"
        return f[:, ::-1]

    monkeypatch.setattr(tool.board_union, "probability_map", predict)
    result = tool._frame(truth, image, [("T", "E")] * 3)
    assert calls == ["T", "E", "T"] * 3
    assert result["side"] == expected.sum()
    for group in result["table"]:
        for actual, values in zip(group, (t, e, (t + e) / 2, (t + f) / 2), strict=True):
            for level, row in zip(tool.GRID, actual, strict=True):
                pred = values >= np.float32(level)
                assert row == [
                    (pred & truth).sum(),
                    (pred | truth).sum(),
                    (pred & (expected == 1)).sum(),
                ]


def _example():
    proof = dict(
        part="val",
        dataset="example",
        dataset_fp="a",
        split_fp="b",
        seeds=[42, 137, 2026],
        archives={},
        valid_label_fp="d",
        frames=[
            dict(image=f"valid/{i}.png", target_pixels=n, net_frame=i == 1)
            for i, n in enumerate((2, 4))
        ],
        components={"large_oblique_side": {"components": 0, "frames": 0, "target_pixels": 0}},
    )
    a = np.zeros((2, 3, 4, 19, 3), np.int64)
    a[0, :, :, :, :2] = [2, 2]
    a[0, :, :, 6:, 0] = 0
    a[1, :, :, :, :2] = [4, 8]
    a[1, :, :, 6:, 1] = 4
    a[:, :, 2:, :, :2] = np.array([[2, 2], [4, 4]])[:, None, None, None, :]
    return proof, [dict(side=0, table=row.tolist()) for row in a]


def test_threshold_tie_leave_one_out_and_paired_frames(tool):
    proof, frames = _example()
    result = tool._summary(proof, frames)
    a = result["methods"]["T"]
    assert a["thresholds"] == [0.95] * 3
    assert a["chosen"]["iou"]["mean"] == pytest.approx(4 / 6)
    assert a["fixed30"]["iou"]["mean"] == pytest.approx(6 / 10)
    assert a["leave_one_out"]["iou"]["mean"] == pytest.approx(4 / 10)
    comparison = result["paired"]["T_to_TF"]
    assert comparison["side_recall"] is None
    assert comparison["iou"]["delta"]["mean"] == pytest.approx(1 / 3)
    assert comparison["iou"]["p95"] == [0, 1]


def test_cli_replays_counts_without_loading_network_and_rejects_drift(tool, monkeypatch):
    proof, frames = _example()
    monkeypatch.setattr(tool, "_sources", lambda: proof)
    monkeypatch.setattr(tool, "_rebuild", lambda _: frames)
    runner = CliRunner()
    first = runner.invoke(tool.main, ["--rebuild"])
    assert first.exit_code == 0, first.output
    data = json.loads(first.output)
    args = ["--from-counts", data["counts_fp"]]
    monkeypatch.setattr(tool, "_rebuild", lambda _: pytest.fail("不得重建"))
    replay = runner.invoke(tool.main, args, input=first.output)
    assert replay.exit_code == 0 and json.loads(replay.output) == {**data, "mode": "replay"}
    counts = data["counts"]
    counts["inputs"]["part"] = "test"
    for fp in (args[1], fingerprint_of(counts)):
        error = runner.invoke(tool.main, ["--from-counts", fp], input=json.dumps(data))
        assert error.exit_code == 1 and json.loads(error.output)["ok"] is False
    for opts in ([], ["--rebuild", "--part", "test"], ["--rebuild", *args]):
        assert runner.invoke(tool.main, opts).exit_code == 2


def test_test_partition_rejected_before_metrics_masks_or_rgb(tool, monkeypatch, tmp_path):
    ref = "football-board-sn/mask-eval/20261226-010100-abcd"
    groups = dict(tune=[ref] * 3, union_edge=[ref] * 3)
    monkeypatch.setattr(tool, "get_workspace", lambda: tmp_path)
    monkeypatch.setattr(tool, "read_yaml", lambda _path: {"groups": groups})
    source = tool.pairs.source
    monkeypatch.setattr(source, "_run", lambda *_: (tmp_path, {"summary": {"part": "test"}}))
    for attr in ("_labels", "_read", "read_json"):
        monkeypatch.setattr(source, attr, lambda *_: pytest.fail("不得读取测试归档明细或图像"))
    monkeypatch.setattr(tool, "_network", lambda _: pytest.fail("不得读权重"))
    with pytest.raises(ConfigError, match="验证归档"):
        tool.analyze()


@pytest.mark.parametrize("value", [-1, 3, 0, 1.2])
def test_invalid_count_or_nonmonotone_sweep(tool, value):
    proof, frames = _example()
    frames[0]["table"][0][0][0][0] = value
    with pytest.raises(ConfigError):
        tool._summary(proof, frames)

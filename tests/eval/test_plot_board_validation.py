"""使用最小索引图和模拟归档检查科研图，不依赖本机中文字体。"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")


@pytest.fixture
def plot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("plot_board_validation")


def test_color_coding_and_inconsistent_intersection(plot):
    truth = np.array([[False, False, True, True]])
    pred = np.array([[False, True, False, True]])
    record = {
        "target_pixels": 2,
        "predicted_pixels": 2,
        "intersection": 1,
        "union": 3,
        "iou": 1 / 3,
    }
    im = plot.difference(truth, pred, record)
    assert im.size == (4, 1)
    assert [bytes(im.getpixel((x, 0))).hex() for x in range(4)] == [
        c[1:].lower() for c in (plot.INK, plot.FP, plot.FN, plot.TP)
    ]
    for row in ({"intersection": 0, "union": 3}, {"intersection": 1, "union": 2}, {"iou": 0.5}):
        with pytest.raises(ConfigError):
            plot.difference(truth, pred, {**record, **row})


def test_summary_seed_order_stdev_and_scene_means(plot):
    runs = {
        seed: SimpleNamespace(
            metrics={
                "global_iou": 0.8 + i / 10,
                "scenes": {
                    plot.NET: {"global_iou": 0.63 + i / 10},
                    plot.REST: {"global_iou": 0.85},
                },
            }
        )
        for i, seed in enumerate(plot.SEEDS)
    }
    stats = plot.summary(dict(reversed(list(runs.items()))))
    assert stats["scores"] == pytest.approx([80, 90, 100])
    assert stats["sd"] == pytest.approx(10)
    assert stats["mean"] == pytest.approx(90)
    assert stats["scenes"] == pytest.approx([73, 85])
    assert tuple(plot.NAMES) == plot.ALL_BOARD_GROUPS


@pytest.mark.parametrize("case", ["same", "partial", "unknown", "test", "seed"])
def test_refuses_invalid_comparison_before_opening_archives(plot, monkeypatch, tmp_path, case):
    monkeypatch.setattr(plot, "read_groups", lambda *_: pytest.fail("不应读取验证记录"))
    font = str(Path(__file__))
    out = tmp_path / "example.png"
    args = [
        "--reference",
        "ratio4",
        "--candidate",
        {"same": "ratio4", "partial": "light", "unknown": "not_registered"}.get(case, "union"),
        "--through",
        "detail",
        "--seed",
        "0" if case == "seed" else "42",
        "--font",
        font,
        "--bold",
        font,
        "--output",
        str(out),
    ]
    if case == "test":
        args.extend(["--part", "test"])
    result = CliRunner().invoke(plot.main, args)
    assert result.exit_code in (1, 2) and not out.exists()


def test_report_rejects_non_board_manifest(plot, monkeypatch):
    monkeypatch.setattr(plot, "read_yaml", lambda _: {"task": "logo"})
    with pytest.raises(ConfigError, match="栏面"):
        plot.read_groups("ratio4", None)


@pytest.mark.parametrize("broken", ["input", "mirror", "reuse", "scene", "ok"])
def test_archive_relationships_are_checked(plot, monkeypatch, broken):
    labels = [Path(f"{i:03d}.png") for i in range(100)]

    class Label:
        shape = (1080, 1920)
        size = 1080 * 1920

        def __init__(self, path):
            self.net = int(path.stem) < 56

        def __eq__(self, value):
            return np.array([value != 2 or self.net])

    monkeypatch.setattr(
        plot.pairs.source, "_labels", lambda part: labels if part == "valid" else pytest.fail()
    )
    monkeypatch.setattr(plot.pairs.source, "_read", lambda path, mode: Label(path))
    monkeypatch.setattr(
        plot,
        "read_yaml",
        lambda _: {"task": "board", "groups": {"ratio4": "a", "ratio2": "b"}, "hflip": "c"},
    )

    def index(group):
        results = {}
        for seed in plot.SEEDS:
            flip = group == "c"
            m = {
                "ref": f"{group}-{seed}",
                "model": f"{'b' if flip else group}-{seed}",
                "dataset": "data",
                "dataset_fp": "df",
                "raw_fp": "rf",
                "split_fp": "sf",
                "arch": "arch",
                "weights_sha256": str(seed),
                "imgsz": 960,
                "params": {"hflip": True} if flip else {},
            }
            rows = [
                {
                    "image": "valid/" + p.name,
                    "target_pixels": 1,
                    "scene": plot.NET if i < 56 else plot.REST,
                }
                for i, p in enumerate(labels)
            ]
            if group == "b" and broken == "input":
                m["raw_fp"] = "bad"
            if flip and broken == "mirror":
                m["weights_sha256"] = "bad"
            if group == "b" and broken == "reuse":
                m["model"] = f"a-{seed}"
            if group == "b" and broken == "scene":
                rows[0]["scene"], rows[90]["scene"] = plot.REST, plot.NET
            results[seed] = SimpleNamespace(
                metrics=m, masks=labels, rows=rows, verify=lambda sizes: None
            )
        return results

    monkeypatch.setattr(plot.pairs, "_index", index)
    if broken == "ok":
        assert list(plot.read_groups("ratio2", "ratio2")[0]) == ["ratio4", "ratio2", "hflip"]
    else:
        with pytest.raises(ConfigError):
            plot.read_groups("ratio2", "ratio2")

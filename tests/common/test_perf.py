"""计时工具：timer、timed、benchmark，以及随运行保存与汇总。"""

import time

import pytest

from pitchside_ads.common.fileio import read_json, read_jsonl
from pitchside_ads.common.perf import benchmark, format_seconds, summarize_perf, timed, timer
from pitchside_ads.common.run import start_run


def test_timer_measures_and_marks_failure():
    """timer 量出耗时；代码块出错时记为失败，异常照常抛出。"""
    with timer("睡一会") as t:
        time.sleep(0.01)
    assert t.seconds >= 0.009
    assert t.ok
    with pytest.raises(ValueError), timer("会出错") as failed:
        raise ValueError
    assert not failed.ok


def test_timer_outside_run_writes_nothing(workspace):
    """不在运行之中时，计时不写任何文件。"""
    with timer("运行之外"):
        pass
    assert not list((workspace / "runs").rglob("perf.jsonl"))


def test_timer_inside_run_records_and_summarizes(workspace):
    """运行之中的计时逐条写进 perf.jsonl，结束时按名称汇总进 run.json。"""
    with start_run("demo") as run:
        for _ in range(3):
            with timer("读取"):
                pass
        with timer("写出"):
            pass
    records = read_jsonl(run.dir / "perf.jsonl")
    assert [r["name"] for r in records] == ["读取", "读取", "读取", "写出"]
    perf = read_json(run.dir / "run.json")["summary"]["perf"]
    assert perf["读取"]["count"] == 3
    assert set(perf["读取"]) == {"count", "total_s", "mean_s", "p95_s", "max_s"}


def test_timed_builds_name_from_arguments(workspace):
    """timed 装饰器用参数拼出计时名称，并原样返回函数的结果。"""

    @timed("读取:{fmt}")
    def read(path, fmt="voc"):
        return path

    with start_run("demo") as run:
        assert read("a") == "a"  # 返回值原样传回
        read("b", fmt="coco")
    names = [r["name"] for r in read_jsonl(run.dir / "perf.jsonl")]
    assert names == ["读取:voc", "读取:coco"]  # 默认值也能用于命名


def test_benchmark_statistics():
    """benchmark 先预热再正式测量，给出最小值、中位数、P95 和最大值。"""
    calls = []
    stats = benchmark(calls.append, 1, repeat=10, warmup=2)
    assert len(calls) == 12  # 预热 2 次 + 正式 10 次
    assert stats["repeat"] == 10
    assert stats["min_s"] <= stats["median_s"] <= stats["p95_s"] <= stats["max_s"]


def test_summarize_perf_p95(tmp_path):
    """汇总时按最近秩法计算 P95：1 到 20 秒的 20 条记录，P95 是 19 秒。"""
    path = tmp_path / "perf.jsonl"
    path.write_text(
        "".join(f'{{"name": "a", "seconds": {i}, "ok": true}}\n' for i in range(1, 21)),
        encoding="utf-8",
    )
    summary = summarize_perf(path)["a"]
    assert summary["count"] == 20
    assert summary["p95_s"] == 19  # 第 ceil(0.95 × 20) = 19 个值
    assert summary["max_s"] == 20


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0.000012, "12 µs"), (0.0123, "12.3 ms"), (1.5, "1.50 秒"), (75, "1 分 15 秒")],
)
def test_format_seconds(seconds, text):
    """耗时写成便于阅读的单位：微秒、毫秒、秒。"""
    assert format_seconds(seconds) == text

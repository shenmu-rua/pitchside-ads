"""历史列表、统计与导出（M5：FR-W6、FR-W8、FR-W16；AC-4 的手算例子）。"""

import sqlite3
from datetime import date, datetime, timedelta

import pytest

from pitchside_api import history
from pitchside_api.app import API_PREFIX

A, B = "helmet/train/20261214-100000-aaaa", "helmet/train/20261214-110000-bbbb"


@pytest.fixture
def add(client):
    """直接往数据库里写一条历史记录：add("2026-12-07T09:00:00+08:00", A, violation=True)。"""
    db, counter = client.app.state.pitchside.db, iter(range(10_000))

    def make(created_at, model=A, *, violation=False, filename=None):
        n = next(counter)
        db.insert_record(
            {
                "id": f"r{n:04d}", "created_at": created_at, "batch_id": None,
                "filename": filename or f"{n}.jpg", "original_path": f"images/x/r{n}.jpg",
                "rendered_path": f"images/x/r{n}.rendered.jpg", "model_ref": model,
                "model_name": model.split("/")[-1], "backend": "demo",
                "thresholds": {"helmet": 0.5, "head": 0.5}, "alarm_class": "head",
                "detections": [{"cls": "head", "display_name": "未戴安全帽", "score": 0.9, "box": [1, 2, 3, 4]}]
                if violation else [],
                "display_names": {"helmet": "已戴安全帽", "head": "未戴安全帽"},
                "violation": violation, "width": 64, "height": 48,
            }
        )  # fmt: skip
        return f"r{n:04d}"

    return make


@pytest.fixture
def week(add):
    """一周的数据（2026-12-07 星期一 到 12-13 星期日），两个模型；12-10 没有检测。"""
    plan = {  # 日期：[(模型, 违规)]
        "2026-12-07": [(A, True), (A, False), (A, False), (B, True)],
        "2026-12-08": [(A, False)],
        "2026-12-09": [(A, True), (A, True)],
        "2026-12-11": [(B, False), (B, False), (A, True)],
        "2026-12-12": [(A, False)],
        "2026-12-13": [(B, True)],
        "2026-12-14": [(A, True)],  # 下一周的星期一
    }
    for day, items in plan.items():
        for hour, (model, bad) in enumerate(items):
            add(f"{day}T{9 + hour:02d}:00:00+08:00", model, violation=bad)
    return plan


def by_hand(client, start, end, model=None):
    """不经过后端，直接在数据库里数：AC-4 的“与数据库手算一致”。"""
    path = client.app.state.pitchside.db.path
    with sqlite3.connect(path) as conn:
        sql = "SELECT created_at, violation, model_ref FROM records"
        rows = conn.execute(sql).fetchall()
    out = {}
    for created_at, bad, ref in rows:
        day = created_at[:10]
        if start <= day <= end and (model is None or ref == model):
            images, violations = out.get(day, (0, 0))
            out[day] = (images + 1, violations + bad)
    return out


def test_daily_stats_match_a_hand_count(week, client):
    """AC-4：每天的张数、违规张数、违规率与直接数数据库一致；没有检测的日子张数为 0、违规率为空。"""
    points = client.get(
        f"{API_PREFIX}/stats", params={"from": "2026-12-07", "to": "2026-12-13"}
    ).json()
    assert [p["period"] for p in points] == [f"2026-12-{d:02d}" for d in range(7, 14)]
    counted = by_hand(client, "2026-12-07", "2026-12-13")
    for p in points:
        images, violations = counted.get(p["period"], (0, 0))
        assert (p["images"], p["violations"]) == (images, violations)
    first, empty = points[0], points[3]
    assert (first["images"], first["violations"], first["rate"]) == (4, 2, 0.5)
    assert (empty["period"], empty["images"], empty["rate"]) == ("2026-12-10", 0, None)


def test_model_filter_and_weekly_stats(week, client):
    """按模型筛选；按周汇总到那一周的星期一。"""
    only_b = client.get(
        f"{API_PREFIX}/stats", params={"from": "2026-12-07", "to": "2026-12-13", "model": B}
    ).json()
    assert sum(p["images"] for p in only_b) == 4 and sum(p["violations"] for p in only_b) == 2
    weekly = client.get(
        f"{API_PREFIX}/stats", params={"from": "2026-12-07", "to": "2026-12-14", "by": "week"}
    ).json()
    assert weekly == [
        {"period": "2026-12-07", "images": 12, "violations": 6, "rate": 0.5},
        {"period": "2026-12-14", "images": 1, "violations": 1, "rate": 1.0},
    ]


def test_default_range_is_the_last_30_days(client, add, monkeypatch):
    """不给时间范围：最近 30 天（含今天）。31 天前的记录不算。"""
    today = datetime(2026, 12, 14, 15, 0).astimezone()
    monkeypatch.setattr(history, "now", lambda: today)
    add((today - timedelta(days=29)).isoformat(), violation=True)
    add((today - timedelta(days=30)).isoformat(), violation=True)
    points = client.get(f"{API_PREFIX}/stats").json()
    assert len(points) == 30 and points[-1]["period"] == "2026-12-14"
    assert sum(p["images"] for p in points) == 1


def test_bad_ranges_are_explained(client):
    """开始晚于结束、超过两年：400，说明怎么改。"""
    late = client.get(f"{API_PREFIX}/stats", params={"from": "2026-12-14", "to": "2026-12-01"})
    assert late.status_code == 400 and late.json()["hint"]
    long = client.get(f"{API_PREFIX}/stats", params={"from": "2020-01-01", "to": "2026-12-01"})
    assert long.status_code == 400
    bad = client.get(f"{API_PREFIX}/records", params={"from": "12/01/2026"})
    assert bad.status_code == 422 and "from" in bad.json()["message"]


def test_history_filters_and_pages(week, client):
    """按时间、模型、是否违规筛选；分页；新的在前；总数是符合条件的全部。"""
    url = f"{API_PREFIX}/records"
    everything = client.get(url, params={"size": 100}).json()
    assert everything["total"] == 13
    times = [r["created_at"] for r in everything["items"]]
    assert times == sorted(times, reverse=True)
    page = client.get(
        url, params={"from": "2026-12-07", "to": "2026-12-09", "size": 3, "page": 2}
    ).json()
    assert page["total"] == 7 and len(page["items"]) == 3 and page["page"] == 2
    bad_a = client.get(url, params={"model": A, "violation": True}).json()
    assert bad_a["total"] == 5 and all(
        r["violation"] and r["model"]["ref"] == A for r in bad_a["items"]
    )
    assert client.get(url, params={"size": 101}).status_code == 422
    assert client.get(url, params={"to": "2026-12-06"}).json()["total"] == 0


def test_models_seen_in_history(week, client):
    """历史里出现过的模型（模型后来删了也在）：最近用过的在前，带记录数。"""
    seen = client.get(f"{API_PREFIX}/records/models").json()
    assert [(m["ref"], m["records"]) for m in seen] == [(A, 9), (B, 4)]


def test_csv_exports(client, add):
    """导出 CSV：带 BOM、中文表头；以 = 开头的文件名不会被当成公式；统计也能导出。"""
    add("2026-12-14T10:00:00+08:00", violation=True, filename="=HYPERLINK(evil).jpg")
    response = client.get(f"{API_PREFIX}/exports/records.csv", params={"from": "2026-12-14"})
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]
    text = response.content.decode("utf-8")
    assert text.startswith("\ufeff时间,文件名,违规")
    assert "'=HYPERLINK(evil).jpg" in text and "未戴安全帽 0.90" in text and ",是," in text
    stats = client.get(
        f"{API_PREFIX}/exports/stats.csv", params={"from": "2026-12-13", "to": "2026-12-14"}
    ).content.decode("utf-8")
    assert stats.splitlines()[1:] == ["2026-12-13,0,0,", "2026-12-14,1,1,1.0"]


def test_summarize_week_buckets_start_on_monday():
    """纯函数：按周汇总时，周三开头的范围归到那一周的星期一。"""
    points = history.summarize(
        {"2026-12-09": (2, 1)}, date(2026, 12, 9), date(2026, 12, 15), "week"
    )
    assert [(p.period, p.images) for p in points] == [("2026-12-07", 2), ("2026-12-14", 0)]

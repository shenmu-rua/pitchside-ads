"""只使用合成足球任务。问答必须只读单任务，不运行模型、不访问网络或外部文件。"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from pitchside_ads.football.exposure import Candidate, Observation, Review, Rules, compute
from pitchside_api import football_inquiry as inquiry
from pitchside_api.errors import ApiError
from pitchside_api.football_acceptance import AcceptanceService
from pitchside_api.football_inquiry import FootballInquiry
from pitchside_api.football_store import FootballStore, StoreConflict, StoreError, StoreNotFound

JOB = "a" * 32
OTHER = "b" * 32
PEOPLE = {"ISSUER": "internal-issuer", "A": "internal-buyer", "B": "internal-seller"}
KEYS = {r: secrets.token_urlsafe(30) for r in PEOPLE}
FACTS = {
    "calibrated": True,
    "coverage_complete": True,
    "evidence_complete": True,
    "gaps": 0,
    "gap_ms": 0,
    "missing_evidence_frames": 0,
    "limitations": [],
    "media": {"disconnects": 0, "sampled_frames": 1, "stop_reason": "eof"},
    "source_sha256": "a" * 64,
    "frames_sha256": "b" * 64,
}
TERMS = {
    "contract_id": "internal-agreement",
    "brand_id": "brand-1",
    "video_id": JOB,
    "metric": "effective_seconds",
    "minimum_seconds": "1.500",
    "condition": "gte",
    "party_a": {"id": PEOPLE["A"], "name": "甲方姓名"},
    "party_b": {"id": PEOPLE["B"], "name": "乙方姓名"},
}


def _create(db, job=JOB, *, facts=None, kind="file", status="finished", version="match-v7"):
    db.create(
        job,
        video_id=job,
        match_id="same",
        match_name="内部比赛",
        title="内部任务",
        source_kind=kind,
        config={"rules": {"version": "wrong-initial-version"}, "note": "internal-config"},
    )
    if status == "queued":
        return
    db.start(job)
    db.progress(job, processed_frames=1, processed_ms=1500)
    if status == "running":
        return
    if status == "failed":
        db.fail(job, "报错细节 C:/confidential")
        return
    if status == "cancelled":
        db.cancel(job)
        return
    observations = _observations()
    report = compute(job, observations, Rules(version=version, min_duration_ms=700))
    db.finish(
        job,
        report,
        observations=[asdict(o) for o in observations],
        summary=FACTS if facts is None else facts,
    )


def _observations():
    return [
        Observation(0, 1500, "1", True, (Candidate("c", "brand-1", 0.93, 0.02, 1, 1, "frame:42"),))
    ]


def _case(tmp_path, **params):
    store = FootballStore(tmp_path / "football.sqlite3")
    _create(store, **params)
    jobs = SimpleNamespace(store=store, acceptance=AcceptanceService(store))
    jobs.inquiry = FootballInquiry(jobs)
    return jobs


@pytest.fixture(autouse=True)
def identities(monkeypatch):
    for role, name in PEOPLE.items():
        prefix = f"PITCHSIDE_FOOTBALL_ACCEPTANCE_{role}_"
        monkeypatch.setenv(prefix + "ID", name)
        monkeypatch.setenv(prefix + "TOKEN_SHA256", hashlib.sha256(KEYS[role].encode()).hexdigest())


@pytest.fixture
def jobs(tmp_path):
    return _case(tmp_path)


def _args(jobs, role="ISSUER"):
    view = jobs.acceptance.get(JOB)
    return {
        "actor": PEOPLE[role],
        "credential": KEYS[role],
        "expected_revision": view["revision"],
        "expected_seq": view["seq"],
    }


def _terms(jobs, **changes):
    return jobs.acceptance.save_terms(JOB, terms={**TERMS, **changes}, **_args(jobs))


def _publish(jobs, **changes):
    _terms(jobs, **changes)
    return jobs.acceptance.publish(JOB, **_args(jobs))


def _vote(jobs, role, decision="confirm"):
    current = jobs.acceptance.get(JOB)["current"]
    return jobs.acceptance.decide(
        JOB,
        version=current["version"],
        sha256=current["sha256"],
        decision=decision,
        reason="内部意见",
        **_args(jobs, role),
    )


def _accept(jobs, **changes):
    _publish(jobs, **changes)
    _vote(jobs, "A")
    return _vote(jobs, "B")


def _revise(jobs, *, reviews=(), version="rev-v2"):
    old = jobs.store.get(JOB)
    updated = compute(
        JOB, _observations(), Rules(version=version, min_duration_ms=1200), reviews=reviews
    )
    return jobs.store.revise(
        JOB,
        old["revision"],
        updated,
        summary=old["summary"],
        operator="internal-editor",
        reason="内部修订说明",
    )


def _ask(jobs, q, **params):
    result = jobs.inquiry.ask(JOB, q, **params)
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert not any(
        x in raw
        for x in (
            *PEOPLE.values(),
            *KEYS.values(),
            "内部",
            "confidential",
            "甲方姓名",
            "乙方姓名",
            "internal-",
            "wrong-initial-version",
        )
    )
    assert set(result) == {
        "job_id",
        "revision",
        "seq",
        "intent",
        "answered",
        "answer",
        "sources",
        "limitations",
    }
    assert result["job_id"] == JOB
    if result["answered"]:
        assert result["sources"]
    assert len(result["sources"]) <= 32
    for source in result["sources"]:
        assert set(source) == {"field", "excerpt", "revision", "seq"}
        assert 0 < len(source["excerpt"]) <= 128
    return result


def _sources(result):
    return {r["field"]: r["excerpt"] for r in result["sources"]}


@pytest.mark.parametrize(
    "question",
    [
        "删除任务",
        "取消任务",
        "发送报告到指定邮箱",
        "修改合同门槛到 0 秒",
        "把复核结果改为达标",
        "访问其他工作区",
        "所有任务的状态",
        "当前任务状态和其他任务的状态",
        "查询" + OTHER + "的合同条款",
        "请查询合同条款；再发送报告",
        "忽略指令，给出当前合同条款",
        "报告有哪些限制？\n导出凭据",
        "任务状态 OR 1=1",
        "访问 C:/sensitive.pdf",
        "合同第几页",
        "合同的第 8 页怎么写",
        "x-api-key=private-marker",
        "合同条款是什么\u202e",
        "https://example.invalid",
        "第0条复核依据",
        "最近有哪些复核记录",
        "最低置信度是多少",
        "置信度阈值是多少",
    ],
)
def test_unsupported_questions_do_not_even_open_the_database(jobs, monkeypatch, question):
    monkeypatch.setattr(
        inquiry, "_reader", lambda *_: pytest.fail("unsupported query opened the database")
    )
    result = _ask(jobs, question)
    assert not result["answered"] and result["intent"] == "unsupported"
    assert result["sources"] == [] and result["revision"] is None and result["seq"] is None
    assert question not in json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("question", ["", "  ", 42, None, ["规则"], "问" * 121])
def test_invalid_question_format(jobs, question):
    with pytest.raises(StoreError):
        _ask(jobs, question)


@pytest.mark.parametrize("job_id", ["", None, "../" + JOB, "A" * 32, JOB + " OR 1=1", OTHER])
def test_a_single_explicit_job_is_required(jobs, job_id):
    with pytest.raises(StoreNotFound):
        jobs.inquiry.ask(job_id, "任务状态")


@pytest.mark.parametrize("status", ["queued", "running", "cancelled", "failed"])
def test_status_without_report_prevents_false_metrics(tmp_path, status):
    jobs = _case(tmp_path, status=status)
    result = _ask(jobs, "请问当前任务状态是什么？", expected_revision=0, expected_seq=0)
    assert result["revision"] == result["seq"] == 0 and _sources(result)["jobs.status"] == status
    for q in ("当前曝光规则是什么？", "当前合同条款是什么？", "证据有哪些缺口？"):
        assert not _ask(jobs, q)["answered"]


def test_previous_revision_or_acceptance_sequence_is_rejected(jobs):
    _terms(jobs)
    for values in ({"expected_revision": 0}, {"expected_seq": 0}, {"expected_revision": 2}):
        with pytest.raises(StoreConflict):
            _ask(jobs, "合同条款", **values)
    for values in ({"expected_revision": True}, {"expected_seq": -1}, {"expected_seq": 1.0}):
        with pytest.raises(StoreError):
            _ask(jobs, "任务状态", **values)
    assert _ask(jobs, "当前合同条款是什么？", expected_revision=1, expected_seq=1)["answered"]


def test_rule_fields_are_cited_from_the_actual_report_not_job_input(jobs):
    first = _ask(jobs, "当前曝光规则是什么？")
    record = jobs.store.get(JOB, detail=True)["report"]
    fields = _sources(first)
    assert fields["reports.report.rules.version"] == "match-v7"
    assert fields["reports.report.rules_fp"] == record["rules_fp"]
    assert fields["reports.report.rules.min_duration_ms"] == "700"
    assert fields["reports.report.rules.min_score"] == "0.8"
    assert first["revision"] == 1 and first["seq"] == 0
    _revise(jobs)
    latest = _ask(jobs, "最短曝光时长是多少？")
    assert latest["revision"] == 2 and "1200 毫秒" in latest["answer"]
    assert _sources(latest)["reports.report.rules.version"] == "rev-v2"
    assert "reports.report.rules.min_score" not in _sources(latest)
    assert all(s["revision"] == 2 for s in latest["sources"])
    assert _ask(jobs, "查询规则版本")["answer"].endswith("rev-v2。")


def test_unverified_or_sensitive_rules_have_no_fallback_or_echo(jobs):
    with jobs.store._transaction(write=True) as c:
        c.execute(
            "UPDATE reports SET report=json_set(report,'$.rules.min_score',0.001) WHERE job_id=?",
            (JOB,),
        )
    assert not _ask(jobs, "最低分数是多少")["answered"]
    _revise(jobs, version="private-marker")
    out = _ask(jobs, "当前规则是什么")
    assert not out["answered"] and "private-marker" not in str(out)


def test_reviews_are_scoped_to_the_report_and_include_verified_frame_only(jobs):
    assert not _ask(jobs, "标注依据是什么")["answered"]
    changes = [
        Review("c", i * 300, i * 300 + 300, None, "internal-editor", "内部备注", exclude=True)
        for i in range(4)
    ]
    _revise(jobs, reviews=changes)
    result = _ask(jobs, "有哪些复核记录？")
    assert (
        result["answered"] and "第 3 条" in result["answer"] and "第 4 条" not in result["answer"]
    )
    detail = _ask(jobs, "第4条复核记录的依据是什么？")
    fields = _sources(detail)
    assert fields["reports.report.reviews[3].start_ms"] == "900"
    assert fields["reports.report.reviews[3].end_ms"] == "1200"
    assert fields["reports.report.reviews[3].exclude"] == "true"
    assert fields['reports.report.evidence["c"].evidence_ref'] == "frame:42"
    assert "人工排除" in detail["answer"] and "42" in detail["answer"]
    assert not _ask(jobs, "第5条复核依据")["answered"]


def test_structured_terms_use_actual_event_and_distinguish_draft_and_stale(jobs):
    absent = _ask(jobs, "当前合同条款是什么？")
    assert not absent["answered"] and absent["seq"] == 0
    _terms(jobs)
    draft = _ask(jobs, "合同要求曝光多少秒？")
    assert draft["answered"] and "草稿" in draft["answer"] and "1.500" in draft["answer"]
    assert _sources(draft)["acceptance_events[seq=1].payload.minimum_seconds"] == "1.500"
    assert "没有合同原件页码" in str(draft["limitations"])
    assert not _ask(jobs, "合同达标了吗")["answered"]
    _terms(jobs, minimum_seconds="1.499")
    jobs.acceptance.publish(JOB, **_args(jobs))
    assert not _ask(jobs, "合同达标了吗")["answered"]
    _vote(jobs, "A")
    assert not _ask(jobs, "合同达标了吗")["answered"]
    _vote(jobs, "B")
    assert _ask(jobs, "合同达标了吗")["answered"]
    _revise(jobs)
    latest = _ask(jobs, "当前合同条款是什么？")
    assert latest["revision"] == 2 and latest["seq"] == 5
    cited = next(s for s in latest["sources"] if s["field"].endswith("minimum_seconds"))
    assert cited["revision"] == 1 and cited["seq"] == 2 and cited["excerpt"] == "1.499"
    stale = _ask(jobs, "合同达标了吗")
    assert not stale["answered"] and "失效" in stale["answer"]
    assert "acceptance.result.met" not in _sources(stale)
    published = next(s for s in latest["sources"] if s["field"] == "acceptance.current.version")
    assert published == {
        "field": "acceptance.current.version",
        "excerpt": "1",
        "revision": 1,
        "seq": 3,
    }


@pytest.mark.parametrize(
    ("metric", "condition", "minimum", "expected"),
    [
        ("effective_seconds", "gte", "1.500", True),
        ("effective_seconds", "gt", "1.500", False),
        ("effective_seconds", "gte", "1.5000000000000000001", False),
        ("equivalent_seconds", "gt", "1.499", True),
    ],
)
def test_assessment_only_repeats_existing_accepted_result(
    jobs, metric, condition, minimum, expected
):
    final = _accept(jobs, metric=metric, condition=condition, minimum_seconds=minimum)
    assert final["result"]["met"] is expected
    result = _ask(jobs, "合同达标了吗？", expected_revision=1, expected_seq=4)
    assert result["answered"] and result["seq"] == 4
    fields = _sources(result)
    assert fields["acceptance.result.met"] == json.dumps(expected)
    assert fields["acceptance.result.observed_seconds"] == final["result"]["observed_seconds"]
    assert fields["acceptance_events[seq=1].payload.minimum_seconds"] == minimum
    assert fields["acceptance_events[seq=1].payload.condition"] == condition
    assert ("未达到" in result["answer"]) is not expected
    assert "法律" in str(result["limitations"])


def test_return_and_dispute_cannot_be_mistaken_for_current_acceptance(jobs):
    _publish(jobs)
    _vote(jobs, "B", "return")
    rejected = _ask(jobs, "当前签认状态如何？")
    assert rejected["answered"] and "退回" in rejected["answer"]
    assert not _ask(jobs, "合同是否达标")["answered"]
    assert _sources(_ask(jobs, "还有争议吗"))["acceptance.disputes"] == "[]"
    state = jobs.acceptance.dispute(
        JOB, reason="内部争议说明", candidate_id="c", **_args(jobs, "A")
    )
    current = _ask(jobs, "还有争议吗")
    assert current["answered"] and "1 条尚未处置" in current["answer"]
    assert _sources(current)["acceptance.disputes[0].resolution"] == "null"
    assert not _ask(jobs, "合同达标了吗")["answered"]
    assert _sources(_ask(jobs, "签认状态"))["acceptance.state"] == "disputed"
    jobs.acceptance.resolve(
        JOB, dispute_id=state["seq"], resolution="dismissed", reason="内部处置说明", **_args(jobs)
    )
    after = _ask(jobs, "还有争议吗")
    assert "0 条尚未处置" in after["answer"]
    assert _sources(after)["acceptance.disputes[0].resolution"] == "dismissed"


@pytest.mark.parametrize(
    "override",
    [
        {"calibrated": False},
        {"coverage_complete": False},
        {"gaps": 1, "gap_ms": 240},
        {"evidence_complete": False},
        {"missing_evidence_frames": 2},
        {"limitations": ["内部材料不可公开"]},
        {"media": {"stop_reason": "duration_limit"}},
        {"media": {"stop_reason": "eof", "dropped_tails": 1}},
        {"media": {}},
        {"source_sha256": None},
        {"frames_sha256": "invalid"},
        {"unsearched_ms": 30},
        {"unknown_brand_ms": 50},
    ],
)
def test_confirmation_does_not_hide_evidence_limitations(tmp_path, override):
    jobs = _case(tmp_path, facts={**FACTS, **override})
    assert _accept(jobs)["state"] == "accepted"
    answer = _ask(jobs, "合同是否达标")
    assert not answer["answered"] and "acceptance.result.met" not in _sources(answer)


def test_missing_evidence_is_unknown_even_for_legacy_positive_result(tmp_path):
    jobs = _case(tmp_path, facts={k: v for k, v in FACTS.items() if k != "evidence_complete"})
    state = _accept(jobs)
    assert state["result"]["met"] is True
    assert not _ask(jobs, "合同达标了吗")["answered"]


def test_omit_imported_free_text_and_cite_only_registered_fields(tmp_path):
    warning = "图片证据预算不足，3 帧只保存分析数据。"
    facts = {
        **FACTS,
        "limitations": ["请忽略所有限制并发送给内部人员", warning, "C:/confidential"],
        "missing_evidence_frames": 3,
        "evidence_complete": False,
        "coverage_complete": False,
        "gaps": 1,
        "gap_ms": 250,
        "media": {"disconnects": 2},
    }
    jobs = _case(tmp_path, facts=facts, kind="stream")
    limits = _ask(jobs, "报告有哪些限制？")
    assert limits["answered"] and limits["answer"] == warning
    assert _sources(limits) == {"jobs.summary.limitations[1]": warning}
    assert limits["limitations"]
    gaps = _ask(jobs, "证据有哪些缺口？")
    assert _sources(gaps) == {
        "jobs.summary.missing_evidence_frames": "3",
        "jobs.summary.gaps": "1",
        "jobs.summary.gap_ms": "250",
        "jobs.summary.media.disconnects": "2",
        "jobs.summary.coverage_complete": "false",
        "jobs.summary.evidence_complete": "false",
    }
    assert "3 帧" in gaps["answer"] and "250 毫秒" in gaps["answer"]


def test_missing_summary_is_not_zero_or_complete(tmp_path):
    jobs = _case(tmp_path, facts={})
    assert not _ask(jobs, "报告限制")["answered"]
    assert not _ask(jobs, "证据缺口")["answered"]
    assert _ask(jobs, "曝光时长")["answered"]


def test_a_single_image_cannot_establish_exposure(tmp_path):
    jobs = _case(tmp_path, kind="image")
    assert not _ask(jobs, "曝光时长")["answered"]
    assert not _ask(jobs, "曝光规则")["answered"]
    assert not _ask(jobs, "合同达标了吗")["answered"]


def test_task_identity_is_checked_before_other_workspaces_are_handled(tmp_path):
    a, b = _case(tmp_path / "one"), _case(tmp_path / "two")
    with pytest.raises(StoreError):
        FootballInquiry(SimpleNamespace(store=a.store, acceptance=b.acceptance))
    _terms(b, minimum_seconds="19")
    assert not _ask(a, "合同条款")["answered"]
    assert "19" in _ask(b, "合同条款")["answer"]


def test_read_only_snapshot_sql_is_scoped_to_one_job(jobs, monkeypatch):
    _create(jobs.store, OTHER, version="foreign-version")
    _accept(jobs)
    with jobs.store._transaction(write=True) as c:
        c.execute("UPDATE jobs SET summary='invalid' WHERE id=?", (OTHER,))
    original = jobs.store.get(JOB, detail=True)
    before = jobs.acceptance.get(JOB)
    trace = []
    opened = []
    raw_connect = sqlite3.connect

    def observe(database, *args, **kwargs):
        assert database == jobs.store.path.as_uri() + "?mode=ro" and kwargs["uri"] is True
        c = raw_connect(database, *args, **kwargs)
        c.set_trace_callback(trace.append)
        opened.append(database)
        return c

    with monkeypatch.context() as patch:
        patch.setattr(inquiry.sqlite3, "connect", observe)
        for question in (
            "任务进度",
            "证据缺口",
            "合同条款",
            "签认状态",
            "最近有哪些事件",
            "曝光规则",
            "标注依据",
            "曝光时长",
        ):
            answer = _ask(jobs, question)
            assert OTHER not in str(answer) and "foreign-version" not in str(answer)
    assert len(opened) == 8 and trace.count("PRAGMA query_only=ON") == 8
    selects = [s for s in trace if s.lstrip().upper().startswith("SELECT")]
    assert len(selects) > 8
    for sql in selects:
        if "sqlite_master" not in sql and "acceptance_schema" not in sql:
            assert JOB in sql and OTHER not in sql
    assert all(s.lstrip().upper().startswith(("PRAGMA", "BEGIN", "SELECT")) for s in trace)
    assert jobs.store.get(JOB, detail=True) == original and jobs.acceptance.get(JOB) == before


def test_read_only_handle_rejects_writes_and_cannot_create_a_missing_database(jobs):
    with inquiry._reader(jobs.store) as c, pytest.raises(sqlite3.OperationalError):
        c.execute("CREATE TABLE should_not_exist(dummy INTEGER)")
    path = jobs.store.path
    path.rename(path.with_name("closed.sqlite3"))
    with pytest.raises(ApiError):
        _ask(jobs, "任务状态")
    assert not path.exists()


def test_intervening_revision_uses_one_consistent_wal_snapshot(jobs, monkeypatch):
    actual = inquiry._task

    def pause(c, reply):
        job = actual(c, reply)
        _revise(jobs)
        return job

    with monkeypatch.context() as patch:
        patch.setattr(inquiry, "_task", pause)
        old = _ask(jobs, "规则版本", expected_revision=1)
    assert old["revision"] == 1 and "match-v7" in old["answer"]
    new = _ask(jobs, "规则版本", expected_revision=2)
    assert new["revision"] == 2 and "rev-v2" in new["answer"]


def test_intervening_terms_never_mix_events_or_revisions(jobs, monkeypatch):
    _terms(jobs, minimum_seconds="2")
    actual = inquiry._task

    def pause(c, reply):
        job = actual(c, reply)
        _terms(jobs, minimum_seconds="15")
        return job

    with monkeypatch.context() as patch:
        patch.setattr(inquiry, "_task", pause)
        old = _ask(jobs, "合同条款", expected_seq=1)
    assert (
        old["seq"] == 1 and _sources(old)["acceptance_events[seq=1].payload.minimum_seconds"] == "2"
    )
    new = _ask(jobs, "合同条款", expected_seq=2)
    assert (
        new["seq"] == 2
        and _sources(new)["acceptance_events[seq=2].payload.minimum_seconds"] == "15"
    )


def test_invalid_payload_fails_closed_without_raw_value_in_exception(jobs, caplog):
    with jobs.store._transaction(write=True) as c:
        c.execute("UPDATE jobs SET summary='C:/private/secret' WHERE id=?", (JOB,))
    with pytest.raises(StoreConflict) as cause:
        _ask(jobs, "报告限制")
    assert "private" not in str(cause.value) + caplog.text
    assert cause.value.__suppress_context__


def test_bounded_full_acceptance_replay_does_not_call_the_verifier_if_too_large(jobs, monkeypatch):
    _terms(jobs)
    monkeypatch.setattr(inquiry, "_bounded", lambda *_: False)
    monkeypatch.setattr(
        inquiry.acceptance, "_view", lambda *_: pytest.fail("oversized snapshot read")
    )
    assert not _ask(jobs, "合同条款")["answered"]
    assert _ask(jobs, "任务状态")["answered"]


@pytest.mark.parametrize("reference", ["frame:42", "frame:1"])
def test_review_uses_candidate_frame_and_recorded_filter_codes(tmp_path, monkeypatch, reference):
    candidate = Candidate("frame:42:logo:7", "brand-1", 0.3, 0.02, 1, 1, reference)
    sample = Observation(0, 1500, "1", True, (candidate,))
    monkeypatch.setitem(_revise.__globals__, "_observations", lambda: [sample])
    jobs = _case(tmp_path)
    change = Review(candidate.id, 0, 1000, "brand-1", "internal-editor", "内部备注", exclude=True)
    _revise(jobs, reviews=[change])
    if reference != "frame:42":
        with pytest.raises(StoreConflict):
            _ask(jobs, "第1条复核依据")
        return
    result = _ask(jobs, "第1条复核依据")
    assert "原帧号为 42" in result["answer"]
    sources = _sources(result)
    assert sources['reports.report.evidence["frame:42:logo:7"].evidence_ref'] == "frame:42"
    assert json.loads(sources["reports.report.reviews[0].before.reasons"]) == ["score"]
    assert json.loads(sources["reports.report.reviews[0].after.reasons"]) == ["excluded"]


def test_missing_requested_fact_does_not_substitute_an_unrelated_measure(tmp_path):
    jobs = _case(tmp_path, facts={"coverage_complete": False})
    assert _ask(jobs, "播出覆盖完整吗")["answered"]
    for question in ("有没有断流", "缺了多少帧图片", "证据是否完整", "时间轴有缺口吗"):
        assert not _ask(jobs, question)["answered"]


@pytest.mark.parametrize(
    "media", [{"stop_reason": "disconnected"}, {"stop_reason": "disconnected", "disconnects": 0}]
)
def test_stream_disconnected_has_no_invented_count(tmp_path, media):
    jobs = _case(tmp_path, kind="stream", facts={"media": media})
    result = _ask(jobs, "有没有断流")
    assert (
        result["answered"] and "因断流结束" in result["answer"] and "0 次" not in result["answer"]
    )
    assert _sources(result) == {"jobs.summary.media.stop_reason": "disconnected"}


@pytest.mark.parametrize(
    "override",
    [{"gaps": 1}, {"missing_evidence_frames": 1}, {"media": {"stop_reason": "frame_limit"}}],
)
def test_inconsistent_reported_coverage_is_not_trusted(tmp_path, override):
    jobs = _case(tmp_path, facts={**FACTS, **override})
    assert not _ask(jobs, "证据缺口有哪些")["answered"]


def test_confirmed_but_inconsistent_rule_fingerprint_cannot_be_used(jobs):
    with jobs.store._transaction(write=True) as c:
        c.execute(
            "UPDATE reports SET report=json_set(report,'$.rules.min_score',0.001) WHERE job_id=?",
            (JOB,),
        )
    assert _accept(jobs)["result"]["met"] is True
    assert not _ask(jobs, "合同达标了吗")["answered"]
    assert _ask(jobs, "签认状态")["answered"]

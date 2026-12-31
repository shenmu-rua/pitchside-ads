"""仅合成图像、独立 AVI 和模拟直播。使用正式曝光核算、SQLite、验收及报告包。"""

import hashlib
import json
import secrets
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.export_verify import verify_bundle
from pitchside_ads.football.media import DecodedFrame
from pitchside_ads.football.plugins import media_sampler
from pitchside_api import football_jobs as jobs
from pitchside_api import football_recovery as recovery
from pitchside_api.errors import ApiError
from pitchside_api.football_jobs import FootballJobs
from pitchside_api.football_store import FootballStore, StoreConflict, StoreError, StoreNotFound

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
_NAMES = {"ISSUER": "reviewer", "A": "buyer", "B": "seller"}
_KEYS = {r: secrets.token_urlsafe(32) for r in _NAMES}
_STREAMS = {"pitch": "rtsp://example.invalid/private-channel"}


class _Board:
    task = "segment"

    def predict(self, image, size):
        assert image.size == size
        mask = np.zeros((image.height, image.width), dtype=bool)
        mask[8:32, 4:92] = True
        return mask


class _Logo:
    task = "obb"

    def predict(self, image, size):
        return [{"quad": [5, 4, 25, 4, 25, 19, 5, 19], "score": 0.99}]


class Models:
    def __init__(self):
        self.loads = 0
        self.verified = 0
        self.entered = Event()
        self.resume = Event()
        self.resume.set()

    def catalog(self):
        return {"board": [{"id": "a"}], "logo": [{"id": "b"}], "brand": []}

    def snapshot(self, *, board, logo, brand, device):
        assert board == "a" and logo in (None, "b") and brand is None and device == "cpu"
        return {
            "board": {"id": board},
            "logo": {"id": logo} if logo else None,
            "brand": {"enabled": False},
            "device": device,
        }

    def load(self, snapshot):
        self.loads += 1
        self.entered.set()
        assert self.resume.wait(30)
        return SimpleNamespace(
            board=_Board(),
            logo=_Logo() if snapshot["logo"] else None,
            brand=None,
            verify=self.verify,
        )

    def verify(self):
        self.verified += 1


@pytest.fixture
def service(tmp_path, monkeypatch):
    for role, name in _NAMES.items():
        prefix = f"PITCHSIDE_FOOTBALL_ACCEPTANCE_{role}_"
        monkeypatch.setenv(prefix + "ID", name)
        monkeypatch.setenv(
            prefix + "TOKEN_SHA256", hashlib.sha256(_KEYS[role].encode()).hexdigest()
        )
    svc = FootballJobs(tmp_path / "f", models=Models(), streams=_STREAMS, max_pending=1)
    try:
        yield svc
    finally:
        svc.models.resume.set()
        svc.close()


def _image():
    file = BytesIO()
    Image.new("RGB", (96, 40), 30).save(file, "PNG")
    file.seek(0)
    return file


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 40))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 不提供 MJPEG 编码器")
    try:
        for _ in range(20):
            img = np.full((40, 96, 3), 30, dtype=np.uint8)
            img[:, 1::4] = 220
            writer.write(img)
    finally:
        writer.release()
    return path.read_bytes()


def _done(svc, job, *, status="finished", exported=True):
    with svc._changed:
        assert svc._changed.wait_for(lambda: not svc._queue and svc._active is None, timeout=45)
    row = svc.get(job, detail=True)
    assert row["status"] == status, row["error"]
    if status == "finished" and exported:
        assert row["export_status"] == "ready", row["audit"]
    return row


def _facts(svc, job, archive):
    path = svc.archive(job, archive["archive"])
    assert hash_file(path) == archive["sha256"] == archive["archive_sha256"]
    with ZipFile(path) as zipped:
        assert zipped.testzip() is None and "report.md" in zipped.namelist()
        assert "verify.py" in zipped.namelist()
        facts = json.loads(zipped.read("facts.json"))
    verify_bundle(path.with_suffix(""), manifest_sha256=archive["manifest_sha256"])
    return facts


@pytest.mark.parametrize("ratio", ["", "bad", "-1", "nan", "1.2"])
def test_invalid_visibility_limit_refused(tmp_path, monkeypatch, ratio):
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO", ratio)
    with pytest.raises(ApiError, match="栏面最低占比"):
        FootballJobs(tmp_path / "f", models=Models())


def test_visibility_limit_is_pinned_at_start(tmp_path, monkeypatch, video):
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO", "0.001")
    service = FootballJobs(tmp_path / "f", models=Models())
    try:
        monkeypatch.delenv("PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO")
        job = service.submit_file(BytesIO(video), filename="match.avi", board="a")
        row = _done(service, job["id"])
        assert row["config"]["board_visibility"] == {"min_area_ratio": 0.001}
        assert "board_logos" not in row["config"]
    finally:
        service.close()


def test_vote_choice_requires_explicit_visibility_for_brand_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_VOTE_CHOICE", "private-table.json")
    monkeypatch.delenv("PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO", raising=False)
    models = Models()
    svc = FootballJobs(tmp_path / "f", models=models)
    try:
        assert svc.vote_review_enabled
        entries = models.catalog()
        entries["board"].append({"id": "bundle:board-seed-42"})
        monkeypatch.setattr(models, "catalog", lambda: entries)
        assert svc.catalog()["board"] == [{"id": "a"}]
        assert len(entries["board"]) == 2
        plain = svc.submit_file(_image(), filename="one.png", board="a", logo="b")
        assert "vote_review" not in _done(svc, plain["id"])["config"]
        monkeypatch.setattr(models, "snapshot", lambda **kwargs: kwargs)
        with pytest.raises(ApiError, match="最低占比"):
            svc.submit_file(_image(), filename="two.png", board="a", logo="b", brand="gallery:c")
    finally:
        svc.close()


@pytest.mark.parametrize("detail", [False, True])
def test_vote_worker_rechecks_before_publish(tmp_path, monkeypatch, detail, request):
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_VOTE_CHOICE", "private-table.json")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO", "0.001")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_VOTE_DETAIL", "1" if detail else "0")
    models = Models()
    pin = {"choice_sha256": "c" * 64}
    events = []

    def snapshot(main, path):
        assert path == "private-table.json"
        events.append("pin")
        return pin

    def reject():
        events.append("verify")
        raise ConfigError("private-table.json")

    runner = SimpleNamespace(verify=reject)

    def load(main, path, frozen):
        assert path == "private-table.json" and frozen == pin
        events.append("load")
        return runner

    real = jobs.run_analysis

    def analyze(**kwargs):
        assert kwargs.pop("vote_review") is runner
        events.append("analysis")
        return real(**kwargs)

    initial = models.snapshot(board="a", logo="b", brand=None, device="cpu")
    monkeypatch.setattr(models, "snapshot", lambda **kwargs: initial)
    monkeypatch.setattr(models, "vote_snapshot", snapshot, raising=False)
    monkeypatch.setattr(models, "load_vote_review", load, raising=False)
    monkeypatch.setattr(jobs, "run_analysis", analyze)
    svc = FootballJobs(tmp_path / "f", models=models)
    try:
        monkeypatch.delenv("PITCHSIDE_FOOTBALL_VOTE_CHOICE")
        job = svc.submit_file(
            BytesIO(request.getfixturevalue("video")) if detail else _image(),
            filename="input.avi" if detail else "input.png",
            board="a",
            logo="b",
            brand="gallery:c",
        )
        row = _done(svc, job["id"], status="failed")
        assert events == ["pin", "load", "analysis", "verify"]
        assert row["config"]["vote_review"] == pin
        assert bool(row["config"].get("board_logos", {}).get("detail_recheck")) is detail
        assert not row["exports"] and row["revision"] == 0
        assert "private-table" not in json.dumps(row)
    finally:
        svc.close()


def test_local_marks_without_embedding_gallery_use_bounded_template_search(service, video):
    data = BytesIO()
    Image.fromarray(np.random.default_rng(93).integers(0, 256, (22, 62, 3), dtype=np.uint8)).save(
        data, "PNG"
    )
    raw = data.getvalue()
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        item = dict(filename="logo.png", brand="Example", sha256=hashlib.sha256(raw).hexdigest())
        z.writestr("gallery.json", json.dumps({"items": [item]}))
        z.writestr("logo.png", raw)
    job = service.submit_file(
        BytesIO(video), filename="match.avi", board="a", logo="b", mark_archive=archive
    )
    # The stub returns model IDs only. The exported trial needs full detector provenance.
    row = _done(service, job["id"], exported=False)
    assert row["export_status"] == "failed"
    locator = row["config"]["board_logos"]
    assert locator["match_marks"] and "vote_review" not in row["config"]
    assert row["summary"]["brand_evidence"]["gallery_sha256"] == locator["marks_sha256"]
    assert row["summary"]["stages"]["brand"] == "commercial-template-v1"
    assert not row["summary"]["calibrated"]
    assert row["report"]["brands"] == []


def test_independent_video_has_no_fake_brands_and_archive_is_verifiable(service, video):
    submitted = service.submit_file(BytesIO(video), filename="match.avi", title="上半场", board="a")
    job = submitted["id"]
    assert submitted["status"] == "queued"
    row = _done(service, job)
    assert service.source(job).read_bytes() == video
    assert row["title"] == "上半场" and row["source_kind"] == "file"
    assert row["summary"]["source_sha256"] == hashlib.sha256(video).hexdigest()
    assert row["summary"]["coverage_complete"] and row["summary"]["evidence_complete"]
    assert row["processed_ms"] == row["report"]["board_visible_ms"] == 2000
    assert row["processed_frames"] == 4 and row["progress_ratio"] == 1
    assert row["config"]["models"]["brand"]["enabled"] is False
    assert row["report"]["brands"] == [] and row["summary"]["stages"]["brand"] == "no_logo_model"
    assert service.models.verified == 1
    index = service.list_jobs(status="finished")
    assert index == {"total": 1, "items": [service.get(job)]}
    assert (
        not {"config", "observations", "report", "frames", "audit", "exports"}
        & index["items"][0].keys()
    )
    page = service.frames(job, offset=1, limit=1)
    assert page["total"] == 4 and len(page["items"]) == 1
    frame = page["items"][0]
    assert frame["frame_index"] == 5
    for kind in ("original", "overlay", "mask"):
        assert hash_file(service.evidence(job, 5, kind)) == frame[kind + "_sha256"]
    for bad in ("../mask", "mask.png", "source"):
        with pytest.raises(ApiError):
            service.evidence(job, 5, bad)
    with pytest.raises(StoreNotFound):
        service.evidence(job, 1, "mask")
    facts = _facts(service, job, row["exports"][0])
    assert facts["report"] == row["report"]
    assert facts["acceptance"] is None
    assert facts["frames"] == service.frames(job)["items"]
    assert facts["assist"]["mode"] == "local"
    assert not any(p.name.startswith(".") for p in service.root.iterdir())


def test_offline_recovery_preserves_every_video_export(tmp_path, service, video):
    job = service.submit_file(BytesIO(video), filename="match.avi", board="a")["id"]
    row = _done(service, job)
    issued = [row["exports"][0], service.export(job)]
    frames = service.frames(job)
    service.close()
    backup, destination = tmp_path / "backup", tmp_path / "recovered"
    result = recovery.create_backup(service.root, backup)
    digest = result["manifest_sha256"]
    assert recovery.verify_backup(backup, manifest_sha256=digest) == result
    recovery.restore_backup(backup, destination, apply=True, manifest_sha256=digest)
    restored = FootballJobs(destination, models=Models())
    try:
        assert restored.source(job).read_bytes() == video
        assert restored.frames(job) == frames
        assert restored.get(job, detail=True)["exports"] == issued
        for entry in issued:
            assert _facts(restored, job, entry)["report"] == row["report"]
    finally:
        restored.close()

    # A complete pair can disappear without leaving a broken ZIP or a stray directory.
    reports = service.root / "jobs" / job / "reports"
    for key in ("directory", "archive"):
        name = issued[0][key]
        (reports / name).rename(tmp_path / name)
    failed = tmp_path / "incomplete"
    with pytest.raises(recovery.RecoveryError, match="导出审计"):
        recovery.create_backup(service.root, failed)
    assert not failed.exists()


def test_image_has_no_timing_and_rejects_estimates(service):
    job = service.submit_file(_image(), filename="a.png", board="a", logo="b")["id"]
    row = _done(service, job)
    assert row["source_kind"] == "image" and row["processed_ms"] == 0
    assert row["observations"] == [] and row["report"]["brands"] == []
    assert _facts(service, job, row["exports"][0])["time_applicable"] is False
    assert service.frames(job)["items"][0]["brand_status"] == "no_gallery"
    with pytest.raises(StoreConflict):
        service.revise(job, expected_revision=1, operator="甲", reason="计价", rules={})
    with pytest.raises(ApiError):
        service.submit_file(_image(), filename="b.png", board="a", rates=[{}])


@pytest.mark.parametrize("before", [False, True])
def test_scoreboard_config_pinned_and_exported(tmp_path, monkeypatch, before):
    layout = dict(columns=[0, 0.25, 0.5, 0.75, 1], top=0.25, bottom=0.75, contrast=0.3)
    if before:
        layout["before_inference"] = True
    path = tmp_path / "private-layout.json"
    path.write_text(json.dumps(layout), encoding="utf-8")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_SCOREBOARD", str(path))
    svc = FootballJobs(tmp_path / "f", models=Models())
    try:
        path.write_text("{}", encoding="utf-8")
        image = Image.new("RGB", (96, 40), "black")
        image.paste("red", (24, 10, 48, 30))
        image.paste("white", (72, 10, 96, 30))
        file = BytesIO()
        image.save(file, "PNG")
        file.seek(0)
        job = svc.submit_file(file, filename="a.png", board="a", logo="b")["id"]
        row = _done(svc, job)
        facts = _facts(svc, job, row["exports"][0])
        assert (
            facts["summary"]["scoreboard"] == layout == row["config"]["board_logos"]["scoreboard"]
        )
        assert path.name not in json.dumps(facts)
        if before:
            assert facts["frames"][0]["masked_scoreboard"] == [0, 10, 96, 30]
            assert facts["frames"][0]["board_pixels"] == 88 * 4
        else:
            assert facts["frames"][0]["logos"][0]["reasons"] == ["scoreboard"]
        assert not facts["report"]["evidence"]
    finally:
        svc.close()


def test_cancel_queued_and_running_is_bounded_and_idempotent(service):
    service.models.resume.clear()
    job = service.submit_file(_image(), filename="one.png", board="a")["id"]
    assert service.models.entered.wait(5)
    queued = service.submit_file(_image(), filename="two.png", board="a")["id"]
    extra = _image()
    with pytest.raises(ApiError) as error:
        service.submit_file(extra, filename="three.png", board="a")
    assert error.value.status == 429 and extra.tell() == 0
    for target in (queued, job, job):
        assert service.cancel(target)["status"] == "cancelled"
    service.models.resume.set()
    for target in (job, queued):
        row = _done(service, target, status="cancelled")
        assert row["report"] is None and not row["exports"]
        assert [p.name for p in (service.root / "jobs" / target).iterdir()] == ["source.png"]
    assert service.models.loads == 1


def test_stream_alias_finish_and_rollback_on_cancel(service, monkeypatch):
    waiting = Event()

    def decode(source, stats, stop, **options):
        stats.first_ms = 0
        stats.width, stats.height = 96, 40
        for i in range(9):
            stats.decoded_frames += 1
            stats.last_ms = i * 100
            yield DecodedFrame(np.full((40, 96, 3), 30, dtype=np.uint8), i, i * 100, i * 100, False)
        waiting.set()
        assert stop.wait(30)
        stats.stop_reason = "stopped"

    monkeypatch.setattr(media_sampler, "decode_media", decode)
    assert service.catalog()["streams"] == ["pitch"]
    assert "example.invalid" not in str(service.catalog())
    with pytest.raises(ApiError):
        service.submit_stream("rtsp://example.invalid/private-channel", board="a")
    job = service.submit_stream("pitch", board="a")["id"]
    assert waiting.wait(10)
    assert service.get(job)["processed_frames"] == 1
    assert service.stop(job)["status"] == "running"
    result = _done(service, job)
    assert result["processed_ms"] == 800
    assert result["summary"]["media"]["stop_reason"] == "operator_stop"
    assert not result["summary"]["coverage_complete"]
    assert result["summary"]["source_sha256"] is None
    assert result["config"]["source"] == {"stream_id": "pitch"}
    waiting.clear()
    direct = service.submit_direct("http://127.0.0.1:9911/private-channel", board="a")["id"]
    assert waiting.wait(10)
    assert len(service.live_preview(direct)) == 768 * 432 * 3
    assert service.live_preview(job) is None
    service.stop(direct)
    saved = _done(service, direct)
    assert saved["config"]["source"]["stream_id"].startswith("direct-")
    assert "private-channel" not in str(saved)
    assert service.catalog()["streams"] == ["pitch"]
    with pytest.raises(StoreNotFound):
        service.source(job)
    waiting.clear()
    other = service.submit_stream("pitch", board="a")["id"]
    assert waiting.wait(10)
    service.cancel(other)
    aborted = _done(service, other, status="cancelled")
    assert not aborted["exports"] and not list((service.root / "jobs" / other).iterdir())
    assert all(
        b"private-channel" not in p.read_bytes() for p in service.root.rglob("*") if p.is_file()
    )


def test_interrupted_report_retains_analysis_and_retry(service, monkeypatch):
    with monkeypatch.context() as scoped:

        def fail(*args, **kwargs):
            raise OSError("private")

        scoped.setattr(service, "_publish", fail)
        job = service.submit_file(_image(), filename="a.png", board="a")["id"]
        row = _done(service, job, exported=False)
        assert row["export_status"] == "failed" and not row["exports"]
        assert "private" not in str(row)
    package = service.export(job)
    assert service.get(job, detail=True)["export_status"] == "ready"
    assert _facts(service, job, package)["job"]["revision"] == 1


def test_signatures_changed_during_export_leave_no_new_files(service, video, monkeypatch):
    job = service.submit_file(BytesIO(video), filename="a.avi", board="a")["id"]
    row = _done(service, job)
    _sign(service, job)
    original_publish = service._publish
    reports = service.root / "jobs" / job / "reports"
    before = set(reports.iterdir())

    def race(*args, **kwargs):
        service.acceptance.dispute(job, reason="核对", **_auth(service, job, "A"))
        return original_publish(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(service, "_publish", race)
        with pytest.raises(StoreConflict):
            service.export(job)
    assert set(reports.iterdir()) == before
    assert service.get(job, detail=True)["exports"] == row["exports"]
    assert _facts(service, job, service.export(job))["acceptance"] is None
    assert service.acceptance.get(job)["state"] == "disputed"


def test_output_pair_rollback_when_store_commit_fails(service, monkeypatch):
    def fail(*args, **kwargs):
        raise StoreConflict("test")

    monkeypatch.setattr(service.store, "finish", fail)
    job = service.submit_file(_image(), filename="a.png", board="a")["id"]
    row = _done(service, job, status="failed")
    assert row["report"] is None and not row["exports"]
    assert [p.name for p in (service.root / "jobs" / job).iterdir()] == ["source.png"]


def test_budget_counts_utf8_and_keeps_final_complete_frame(monkeypatch):
    from pitchside_ads.common.fingerprint import canonical_json

    frames = [{"logos": [], "name": "中文"}, {"logos": [{}], "name": "第二个"}]
    size = len(canonical_json(frames).encode("utf-8"))
    monkeypatch.setattr(jobs, "_SOFT_BYTES", size)
    budget = jobs._Budget()
    assert budget(frames[0]) and not budget(frames[1])
    assert budget.size == size
    monkeypatch.setattr(jobs, "MAX_MANIFEST", size)
    with pytest.raises(ApiError):
        budget(frames[0])


def test_previously_finished_without_export_is_retryable_after_restart(service, monkeypatch):
    monkeypatch.setattr(service, "_automatic", lambda *args: None)
    job = service.submit_file(_image(), filename="a.png", board="a")["id"]
    _done(service, job, exported=False)
    service.close()
    restarted = FootballJobs(service.root, models=Models(), streams={})
    try:
        row = restarted.get(job, detail=True)
        assert row["export_status"] == "failed" and row["status"] == "finished"
        assert _facts(restarted, job, restarted.export(job))["job"]["id"] == job
    finally:
        restarted.close()


def test_following_analysis_overlaps_one_archive(service, monkeypatch):
    started, release = Event(), Event()
    automatic = service._automatic
    order = []

    def hold_first(job_id, revision):
        order.append(job_id)
        started.set()
        assert release.wait(30)
        automatic(job_id, revision)

    monkeypatch.setattr(service, "_automatic", hold_first)
    first = service.submit_file(_image(), filename="first.png", board="a")["id"]
    try:
        assert started.wait(15)
        service.models.entered.clear()
        second = service.submit_file(_image(), filename="second.png", board="a")["id"]
        assert service.models.entered.wait(15)
        assert order == [first]
    finally:
        release.set()
    _done(service, second)
    assert order == [first, second]
    assert service.get(first, detail=True)["export_status"] == "ready"


def test_queue_sanitizes_errors_and_recovers_from_worker_fault(service, monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("rtsp://user:private@example.invalid/?token=private")

    with monkeypatch.context() as scoped:
        scoped.setattr(service.models, "verify", fail)
        job = service.submit_file(_image(), filename="safe.png", board="a")["id"]
        row = _done(service, job, status="failed")
        assert "private" not in json.dumps(row) and "private" not in caplog.text
        assert not row["exports"] and row["revision"] == 0
        assert not (service.root / "jobs" / job / "frames").exists()
    next_job = service.submit_file(_image(), filename="next.png", board="a")["id"]
    _done(service, next_job)
    assert not any(p.name.startswith(".") for p in service.root.iterdir())


def test_cannot_substitute_upload_or_published_files(service):
    service.models.resume.clear()
    job = service.submit_file(_image(), filename="safe.png", board="a")["id"]
    assert service.models.entered.wait(5)
    source = service.source(job)
    source.write_bytes(b"new")
    with pytest.raises(ApiError, match="摘要"):
        service.source(job)
    service.models.resume.set()
    _done(service, job, status="failed")
    second = service.submit_file(_image(), filename="next.png", board="a")["id"]
    row = _done(service, second)
    with pytest.raises(StoreNotFound):
        service.archive(second, "../x.zip")
    package = row["exports"][0]["archive"]
    service.archive(second, package).write_bytes(b"fake")
    with pytest.raises(ApiError, match="摘要"):
        service.archive(second, package)
    service.evidence(second, 0, "overlay").write_bytes(b"fake")
    with pytest.raises(ApiError, match="摘要"):
        service.evidence(second, 0, "overlay")
    with pytest.raises(ApiError):
        service.export(second)
    assert len(service.get(second, detail=True)["exports"]) == 1
    (service.root / "jobs" / second / "frames.json").write_text("[]", encoding="utf-8")
    with pytest.raises(StoreError):
        service.frames(second)


def test_no_evidence_and_explicit_caps_do_not_overstate_coverage(tmp_path, video, monkeypatch):
    monkeypatch.setattr(jobs, "_MAX_FRAMES", 2)
    svc = FootballJobs(tmp_path / "limited", models=Models(), streams={}, max_evidence_bytes=0)
    try:
        job = svc.submit_file(BytesIO(video), filename="a.avi", board="a")["id"]
        result = _done(svc, job)
        assert result["summary"]["media"]["stop_reason"] == "frame_limit"
        assert (
            not result["summary"]["coverage_complete"]
            and not result["summary"]["evidence_complete"]
        )
        assert result["processed_frames"] == 2 and result["processed_ms"] == 1000
        assert _facts(svc, job, result["exports"][0])["frames"][0]["overlay"] is None
        with pytest.raises(StoreNotFound):
            svc.evidence(job, 0, "mask")
        job = svc.submit_file(BytesIO(video), filename="b.avi", board="a", max_duration_ms=300)[
            "id"
        ]
        row = _done(svc, job)
        assert row["summary"]["media"]["stop_reason"] == "duration_limit"
        assert row["processed_ms"] == 300 and not row["summary"]["coverage_complete"]
    finally:
        svc.close()


def test_recovery_and_closed_queue(tmp_path):
    root = tmp_path / "f"
    db = FootballStore(root / "football.sqlite3")
    for key in ("1" * 32, "2" * 32):
        db.create(
            key, match_id=key, match_name="重启", video_id=key, source_kind="file", title="未完"
        )
    db.start("2" * 32)
    svc = FootballJobs(root, models=Models(), streams={})
    try:
        assert svc.recovered == 2 and svc.list_jobs(status="failed")["total"] == 2
        assert not svc.models.loads
    finally:
        svc.close()
    svc.close()
    with pytest.raises(ApiError):
        svc.submit_file(_image(), filename="no.png", board="a")


def test_reject_inconsistent_inputs_without_queue_or_directory(service):
    for options in (
        {"title": "https://example.invalid/live"},
        {"sample_fps": True},
        {"max_duration_ms": 0},
        {"sample_fps": float("inf")},
        {"sample_fps": 31},
        {"title": "token=bad"},
        {"rules": {"unknown": 0}},
        {"rules": {"min_score": float("nan")}},
    ):
        with pytest.raises((ApiError, StoreError, ConfigError)):
            service.submit_file(_image(), filename="safe.png", board="a", **options)
    for fn, kwargs in (
        (service.list_jobs, {"limit": 101}),
        (service.list_jobs, {"offset": -1}),
        (service.frames, {"job_id": "0" * 32, "limit": 201}),
    ):
        with pytest.raises(ApiError):
            fn(**kwargs)
    assert service.list_jobs() == {"total": 0, "items": []}
    assert not list((service.root / "jobs").iterdir())


def _auth(service, job, role="ISSUER"):
    view = service.acceptance.get(job)
    return {
        "expected_revision": view["revision"],
        "expected_seq": view["seq"],
        "actor": _NAMES[role],
        "credential": _KEYS[role],
    }


def _sign(service, job):
    api = service.acceptance
    api.save_terms(
        job,
        terms={
            "contract_id": "contract-1",
            "video_id": job,
            "brand_id": "brand",
            "party_a": {"id": "buyer", "name": "广告主"},
            "party_b": {"id": "seller", "name": "播出单位"},
            "metric": "effective_seconds",
            "minimum_seconds": "1.5",
            "condition": "gte",
        },
        **_auth(service, job),
    )
    current = api.publish(job, **_auth(service, job))["current"]
    for role in ("A", "B"):
        api.decide(
            job,
            version=current["version"],
            sha256=current["sha256"],
            decision="confirm",
            **_auth(service, job, role),
        )
    assert api.get(job)["state"] == "accepted"


def test_review_replays_candidates_and_exports_current_decisions(service, video):
    job = service.submit_file(BytesIO(video), filename="review.avi", board="a", logo="b")["id"]
    row = _done(service, job)
    original = row["report"]
    assert original["brands"] == [] and len(original["evidence"]) == 4
    edits = [
        {"candidate_id": k, "start_ms": v["start_ms"], "end_ms": v["end_ms"], "brand_id": "brand"}
        for k, v in original["evidence"].items()
    ]
    args = {
        "expected_revision": 1,
        "operator": "甲",
        "reason": "核对标志",
        "reviews": edits,
        "rules": {"min_duration_ms": 1, "min_clarity": 0, "version": "checked"},
        "rates": [{"start_ms": 0, "end_ms": 10000, "price": "50.0"}],
    }
    revised = service.revise(job, **args)
    assert revised["revision"] == 2 and revised["original_report"] == original
    assert revised["report"]["known_ms"] == revised["summary"]["known_ms"] == 2000
    assert revised["report"]["brands"][0]["brand_id"] == "brand"
    assert revised["observations"] == row["observations"]
    assert revised["report"]["evidence"] == original["evidence"]
    assert [e["revision"] for e in revised["exports"]] == [1, 2]
    assert [v["revision"] for v in service.history(job)] == [1, 2]
    assert service.report(job, 1) == original and service.report(job) == revised["report"]
    with pytest.raises(StoreConflict):
        service.revise(job, **args)
    _sign(service, job)
    package = service.export(job)
    assert package["acceptance_status"] == "accepted"
    facts = _facts(service, job, package)
    assert service.acceptance.verify(facts["acceptance"])["current"]
    assert len(facts["acceptance"]["decisions"]) == 2
    latest = service.revise(job, expected_revision=2, operator="乙", reason="调整费率", rates=[])
    assert latest["report"]["reviews"] == revised["report"]["reviews"]
    assert latest["report"]["rates"] == []
    assert latest["exports"][-1]["acceptance_version"] is None
    assert service.acceptance.get(job)["state"] == "stale"
    assert _facts(service, job, service.export(job))["acceptance"] is None
    assert service.report(job, 2) == revised["report"]
    assert _facts(service, job, package) == facts
    assert not service.acceptance.verify(facts["acceptance"])["current"]
    assert all(key not in json.dumps(facts) for key in _KEYS.values())


def test_changed_review_cannot_borrow_old_attribution(service, video):
    job = service.submit_file(BytesIO(video), filename="who.avi", board="a", logo="b")["id"]
    original = _done(service, job)["report"]
    cid, c = next(iter(original["evidence"].items()))
    row = {
        "candidate_id": cid,
        "start_ms": c["start_ms"],
        "end_ms": c["end_ms"],
        "brand_id": "test",
    }
    first = service.revise(job, expected_revision=1, reviews=[row], operator="甲", reason="首审")
    old = first["report"]["reviews"][0]
    fields = dict(expected_revision=2, expected_seq=0, operator="乙", reason="分段排除")
    for change in [
        dict(exclude=True),
        dict(reason="分段排除"),
        dict(brand_id="other"),
        dict(start_ms=old["start_ms"] + 1),
        dict(operator="乙"),
    ]:
        for call in (service.preview, service.revise):
            with pytest.raises(ApiError, match="本次操作人"):
                call(job, **fields, reviews=[{**old, **change}])
    assert len(service.history(job)) == 2
    rest = list(original["evidence"].items())[1]
    second = {
        "candidate_id": rest[0],
        "start_ms": rest[1]["start_ms"],
        "end_ms": rest[1]["end_ms"],
        "exclude": True,
    }
    preview = service.preview(
        job, **fields, reviews=[{**old, "before": {"brand_id": "ignore"}}, second]
    )
    one, two = preview["report"]["reviews"]
    assert one == old
    assert (two["operator"], two["reason"]) == ("乙", "分段排除")
    assert len(service.history(job)) == 2

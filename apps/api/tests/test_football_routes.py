"""Use isolated workspaces, generated media and throw-away credentials only."""

from __future__ import annotations

import hashlib
import json
import secrets
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from pitchside_api import football_routes, football_services
from pitchside_api.app import create_app, openapi_document
from pitchside_api.config import ApiConfig

ROOT = "/api/v1/football"


def test_openapi_has_video_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("PITCHSIDE_HOME", str(tmp_path / "missing"))
    schema = openapi_document()
    paths = schema["paths"]
    assert "multipart/form-data" in paths[ROOT + "/jobs"]["post"]["requestBody"]["content"]
    assert ROOT + "/jobs/{job_id}/frames/{frame_index}/{kind}" in paths
    replay = paths[ROOT + "/jobs/{job_id}/playback"]["get"]["responses"]["200"]
    assert "X-Playback-Meta" in replay["headers"] and "image/jpeg" in replay["content"]
    assert ROOT + "/streams" in paths and ROOT + "/jobs/{job_id}/decisions" in paths
    assert not (tmp_path / "missing").exists()


def test_no_models_no_disclosure(client):
    r = client.get(ROOT + "/catalog")
    assert r.status_code == 200, r.text
    result = r.json()
    assert result["role"] == "admin" and result["board"] == []
    assert result["streams"] == [] and result["limits"]["max_frames"] == 18000
    assert "no-store" in r.headers["cache-control"]
    assert not result["services"]["auth_enabled"]
    assert result["services"]["vote_review"] is False
    assert client.get(ROOT + "/jobs").json() == {"items": [], "total": 0}
    assert client.get(ROOT + "/jobs/" + "0" * 32).status_code == 404
    assert client.get(ROOT + "/jobs/abc").status_code == 422
    assert client.get(ROOT + "/jobs?limit=101").status_code == 422
    assert client.get(ROOT + "/jobs?credential=ignored").status_code == 400
    assert (
        client.post(ROOT + "/streams", json={"board": "a", "stream_id": "pitch"}).status_code == 400
    )
    assert (
        client.post(
            ROOT + "/streams", json={"board": "a", "stream_id": "https://local.invalid"}
        ).status_code
        == 422
    )
    assert client.post(ROOT + "/verify", json={}).status_code == 400


def test_live_direct_is_native_and_never_echoes_address(client):
    uri = ROOT + "/streams/direct"
    form = {"address": "https://example.invalid/live?private=1", "options": '{"board":"a"}'}
    headers = {"X-Pitchside-Native": "live"}
    assert client.post(uri, data=form).status_code == 403
    assert (
        client.post(uri, data=form, headers={**headers, "Origin": "http://localhost"}).status_code
        == 403
    )
    for value in (
        "https://example.invalid/live?private=1",
        "file:///private",
        "rtsp://private@localhost/x",
        "http://localhost:0/private",
    ):
        reply = client.post(uri, data={**form, "address": value}, headers=headers)
        assert reply.status_code == 422 and "private" not in reply.text
    assert client.get(ROOT + "/jobs/" + "0" * 32 + "/live-preview").status_code == 204


def test_roles_before_upload_and_independent_identities(client, monkeypatch):
    key = secrets.token_urlsafe(28)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_AUTH_ENABLED", "1")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_READ_KEY", key)
    headers = {"X-API-Key": key}
    assert client.get(ROOT + "/catalog").status_code == 401
    r = client.get(ROOT + "/catalog", headers=headers)
    assert r.json()["role"] == "read" and key not in r.text
    assert (
        client.get(
            ROOT + "/jobs", headers={**headers, "Origin": "https://outside.invalid"}
        ).status_code
        == 403
    )
    assert (
        client.post(
            ROOT + "/jobs",
            content=b"broken",
            headers={**headers, "content-type": "multipart/form-data"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            ROOT + "/jobs", content=b"a", headers={"X-Football-Credential": key}
        ).status_code
        == 401
    )
    assert (
        client.get(ROOT + "/jobs/" + "0" * 32 + "/playback?time_ms=0", headers=headers).status_code
        == 403
    )
    assert client.get(ROOT + "/jobs/" + "0" * 32 + "/source", headers=headers).status_code == 403
    assert (
        client.post(ROOT + "/jobs/" + "0" * 32 + "/decisions", headers=headers, json={}).status_code
        == 403
    )
    assert client.get(ROOT + "/jobs", headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 403


def _post(client, bits, name="clip.png", **fields):
    return client.post(
        ROOT + "/jobs",
        files={"file": (name, bits, "application/octet-stream")},
        data={"options": json.dumps({"board": "a", **fields})},
    )


def test_bounded_untrusted_inputs(workspace, image_bytes):
    with TestClient(create_app(ApiConfig(max_football_bytes=64))) as client:
        assert _post(client, image_bytes(fmt="PNG")).status_code == 413
        assert client.post(ROOT + "/jobs", content=b"z" * (1024**2 + 128)).status_code == 413
        assert _post(client, b"no", name="../test.webm").status_code == 400
        assert _post(client, b"no", name="list.m3u8").status_code == 415
        for invalid in (
            {"device": "gpu"},
            {"sample_fps": True},
            {"max_duration_ms": 0},
            {"unknown": 1},
        ):
            assert _post(client, b"no", **invalid).status_code == 422
        assert (
            client.post(
                ROOT + "/jobs",
                files=[("file", ("clip.png", b"1")), ("file", ("clip2.png", b"2"))],
                data={"options": "{}"},
            ).status_code
            == 400
        )
        assert client.get(ROOT + "/jobs").json()["total"] == 0


class _Models:
    def catalog(self):
        return {"board": [{"id": "a"}], "logo": [], "brand": []}

    def snapshot(self, **kwargs):
        return {"board": {"id": "a"}, "logo": None, "brand": {"enabled": False}, "device": "cpu"}

    def load(self, snapshot):
        import numpy as np

        def mask(image, size):
            return np.ones((size[1], size[0]), dtype=bool)

        return SimpleNamespace(
            board=SimpleNamespace(task="segment", device="cpu", predict=mask),
            logo=None,
            brand=None,
            verify=lambda: None,
        )


def _wait(client, reply):
    assert reply.status_code == 202, reply.text
    job = reply.json()["id"]
    service = client.app.state.football
    with service._changed:
        assert service._changed.wait_for(
            lambda: not service._queue and service._active is None, timeout=40
        )
    path = ROOT + "/jobs/" + job
    item = client.get(path + "/detail").json()
    assert item["status"] == "finished", item.get("error")
    assert item["export_status"] == "ready", item["audit"]
    assert item["summary"]["runtime_devices"]["board"] == "cpu"
    assert "observations" not in item and "original_report" not in item
    return path, item


def test_image_evidence_and_export(client, image_bytes):
    pytest.importorskip("numpy")
    client.app.state.football.models = _Models()
    bits = image_bytes(fmt="PNG")
    path, item = _wait(client, _post(client, bits))
    assert (
        client.post(
            path + "/analysis-report", json={"expected_revision": 1, "expected_seq": 0}
        ).status_code
        == 400
    )
    assert client.get(path + "/playback?frame_index=0").status_code == 409
    assert client.get(path + "/source").content == bits
    page = client.get(path + "/frames?limit=1").json()
    assert page["total"] == 1 and page["items"][0]["start_ms"] == 0
    for kind in ("mask", "original", "overlay"):
        data = client.get(path + "/frames/0/" + kind)
        assert data.status_code == 200
        assert hashlib.sha256(data.content).hexdigest() == page["items"][0][kind + "_sha256"]
        assert data.headers["x-content-type-options"] == "nosniff"
    assert client.get(path + "/frames/0/other").status_code == 422
    assert client.get(path + "/frames/2/mask").status_code == 404
    archive = item["exports"][0]
    download = client.get(path + "/exports/" + archive["archive"])
    assert hashlib.sha256(download.content).hexdigest() == archive["archive_sha256"]
    with ZipFile(BytesIO(download.content)) as out:
        assert out.testzip() is None and "report.md" in out.namelist()
    assert (
        client.post(
            path + "/revisions",
            json={"expected_revision": 1, "operator": "一", "reason": "二", "reviews": []},
        ).status_code
        == 409
    )
    assert client.post(path + "/stop").status_code == 409
    assert client.post(path + "/cancel").status_code == 409
    assert (
        client.post(
            path + "/exports",
            json={"expected_revision": 1, "expected_seq": 0, "approve_assist": True},
        ).status_code
        == 400
    )
    assert (
        client.post(path + "/exports", json={"expected_revision": 1, "expected_seq": 0}).status_code
        == 200
    )
    assert client.get(path + "/report?revision=3").status_code == 404


def _video(tmp_path):
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    src = tmp_path / "clip.avi"
    sink = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 48))
    if not sink.isOpened():
        pytest.skip("本机不支持 MJPEG")
    try:
        for i in range(21):
            sink.write(np.full((48, 96, 3), 42 + i, dtype=np.uint8))
    finally:
        sink.release()
    return src.read_bytes()


def test_analysis_report_auth_and_approval_format(client, monkeypatch):
    path = ROOT + "/jobs/" + "0" * 32 + "/analysis-report"
    for role in ("operate", "admin"):
        monkeypatch.setenv("PITCHSIDE_FOOTBALL_" + role.upper() + "_KEY", role * 5)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_AUTH_ENABLED", "1")
    assert client.post(path, content=b"?").status_code == 401
    client.headers.update({"X-API-Key": "operate" * 5})
    assert client.post(path, content=b"?").status_code == 403
    client.headers.update({"X-API-Key": "admin" * 5})
    data = {"expected_revision": 1, "expected_seq": 0}
    assert client.post(path + "?approve_llm=true", json=data).status_code == 400
    assert client.post(path, json={**data, "approve_llm": 1}).status_code == 422
    assert client.post(path, json={**data, "model": "other"}).status_code == 422
    duplicate = '{"approve_llm":false,"approve_llm":true,"expected_revision":1,"expected_seq":0}'
    assert (
        client.post(
            path, content=duplicate, headers={"Content-Type": "application/json"}
        ).status_code
        == 422
    )


def test_analysis_report_video_is_private_versioned_and_read_only(client, tmp_path, monkeypatch):
    jobs = client.app.state.football
    jobs.models = _Models()
    path, item = _wait(client, _post(client, _video(tmp_path), "clip.avi"))
    endpoint = path + "/analysis-report"
    sent = []
    key = secrets.token_urlsafe(32)

    def provider(config, payload, deadline, max_bytes):
        sent.append((config, payload))
        return json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "请按时段检查未识别品牌，并复核画面。",
                        },
                    }
                ]
            }
        ).encode()

    monkeypatch.setattr(football_services, "_send_json", provider)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_ENABLED", "1")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_KEY", key)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_MODEL", "demo-llm")
    base = "https://reports.example.invalid"
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_URL", base + "/v1/chat/completions")
    data = {"expected_revision": 1, "expected_seq": 0}
    preview = client.post(endpoint, json=data)
    assert preview.status_code == 200, preview.text
    assert "no-store" in preview.headers["cache-control"]
    local = preview.json()
    assert local["ready"] and local["mode"] == "local" and local["reason"] == "not_approved"
    assert local["provider_host"] == "reports.example.invalid" and local["model"] == "demo-llm"
    assert len(local["approval_token"]) == 64 and key not in preview.text
    assert client.post(endpoint, json={**data, "approve_llm": True}).status_code == 409
    approved = {**data, "approve_llm": True, "approval_token": local["approval_token"]}
    for field in ("expected_revision", "expected_seq"):
        assert client.post(endpoint, json={**approved, field: 2}).status_code == 409
    with monkeypatch.context() as m:
        m.setenv("PITCHSIDE_FOOTBALL_LLM_URL", base + "/v2/chat/completions")
        assert client.post(endpoint, json=approved).status_code == 409
    assert sent == []
    result = client.post(endpoint, json=approved)
    assert result.status_code == 200 and key not in result.text
    assert result.json()["mode"] == "llm" and "复核画面" in result.json()["text"]
    ((config, payload),) = sent
    assert config == ("reports.example.invalid", "/v1/chat/completions", key)
    assert payload["model"] == "demo-llm" and not payload["stream"]
    assert set(payload) == {"model", "messages", "stream"}
    system, user = payload["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    facts = json.loads(user["content"])
    assert (
        facts
        == local["facts"]
        == {
            **{
                k: item["report"][k]
                for k in ("observed_ms", "board_visible_ms", "known_ms", "unknown_ms")
            },
            "brand_count": 0,
        }
    )
    assert not any(value in str(payload) for value in (key, item["id"], local["approval_token"]))
    assert client.get(path + "/detail").json() == item
    current = jobs.acceptance.get

    def racing(*args):
        body = provider(*args)
        monkeypatch.setattr(jobs.acceptance, "get", lambda job: {**current(job), "seq": 42})
        return body

    monkeypatch.setattr(football_services, "_send_json", racing)
    assert client.post(endpoint, json=approved).status_code == 409


def test_video_replay_and_publication(workspace, tmp_path, monkeypatch):
    roles = {"ISSUER": "investigator", "A": "buyer", "B": "seller"}
    keys = {role: secrets.token_urlsafe(32) for role in roles}
    for role, name in roles.items():
        prefix = f"PITCHSIDE_FOOTBALL_ACCEPTANCE_{role}_"
        monkeypatch.setenv(prefix + "ID", name)
        monkeypatch.setenv(prefix + "TOKEN_SHA256", hashlib.sha256(keys[role].encode()).hexdigest())
    with TestClient(create_app()) as client:
        client.app.state.football.models = _Models()
        path, item = _wait(client, _post(client, _video(tmp_path), "clip.avi"))
        assert item["report"]["observed_ms"] > 0 and item["report"]["brands"] == []
        assert client.get(path + "/frames?limit=1&offset=1").json()["items"][0]["frame_index"] > 0
        for query in (
            "",
            "?time_ms=0&frame_index=0",
            "?frame_index=0&frame_index=1",
            "?time_ms=0&path=x",
        ):
            assert client.get(path + "/playback" + query).status_code == 400
        for query in ("?frame_index=1", "?time_ms=100&max_width=96"):
            preview = client.get(path + "/playback" + query)
            assert preview.status_code == 200, preview.content[:150]
            assert preview.headers["content-type"] == "image/jpeg"
            assert "no-store" in preview.headers["cache-control"]
            meta = json.loads(preview.headers["x-playback-meta"])
            assert meta["archival"] is False and meta["frame_index"] == 1
            assert meta["exact"] and meta["source_ms"] == 100 and meta["limitations"]
            assert hashlib.sha256(preview.content).hexdigest() == meta["jpeg_sha256"]
            assert meta["source_sha256"] == item["summary"]["source_sha256"]
        assert client.get(path + "/playback?max_width=2000&time_ms=0").status_code == 422
        assert client.get(path + "/detail").json() == item
        assert client.get(path + "/report").json() == item["report"]
        view = client.get(path + "/acceptance").json()

        def act(action, role, **kwargs):
            return client.post(
                path + "/" + action,
                headers={"X-Football-Credential": keys[role]},
                json={
                    "actor": roles[role],
                    "expected_revision": view["revision"],
                    "expected_seq": view["seq"],
                    **kwargs,
                },
            )

        terms = {
            "contract_id": "demo",
            "video_id": item["video_id"],
            "brand_id": "brand",
            "party_a": {"id": "buyer", "name": "甲方"},
            "party_b": {"id": "seller", "name": "乙方"},
            "metric": "equivalent_seconds",
            "condition": "gte",
            "minimum_seconds": "2.0",
        }
        assert act("terms", "A", terms=terms).status_code == 403
        reply = act("terms", "ISSUER", terms=terms)
        assert reply.status_code == 200, reply.text
        assert act("publish", "ISSUER").status_code == 409
        view = reply.json()
        assert view["result"]["met"] is None
        view = act("publish", "ISSUER").json()
        frozen = view["current"]
        for role in ("A", "B"):
            result = act(
                "decisions",
                role,
                version=frozen["version"],
                sha256=frozen["sha256"],
                decision="confirm",
            )
            assert result.status_code == 200, result.text
            view = result.json()
        assert view["state"] == "accepted" and view["result"]["met"] is None
        pub = client.get(path + "/publication").json()
        assert client.post(ROOT + "/verify", json=pub).json()["current"]
        assert not any(k in json.dumps(pub) for k in keys.values())
        monkeypatch.setattr(
            football_routes, "assist_report", lambda *a, **kw: pytest.fail("no approval")
        )
        assert (
            client.post(
                path + "/exports",
                json={"expected_revision": 1, "expected_seq": 0, "approve_assist": True},
            ).status_code
            == 409
        )
        release = client.post(
            path + "/exports", json={"expected_revision": 1, "expected_seq": view["seq"]}
        )
        assert release.json()["acceptance_status"] == "accepted"
        trace_path = ROOT + "/trace"
        query = {"by": "job_id", "value": item["id"]}
        match = client.post(trace_path, json=query).json()["items"][0]
        assert match["current"] and match["current_status"] == match["status"] == "accepted"
        assert (
            match["decision_state"] == "accepted"
            and match["party_a"] == match["party_b"] == "confirm"
        )
        assert match["package"]["current"] and match["package"]["acceptance_seq"] == view["seq"]
        assert match["package"]["archive_sha256"] == release.json()["archive_sha256"]
        for by in ("contract_id", "video_id", "reference", "sha256"):
            result = client.post(
                trace_path, json={"by": by, "value": match[by], "revision": 1, "version": 1}
            )
            assert result.json() == {"items": [match], "truncated": False}
            assert not any(k in result.text for k in keys.values())
        assert not client.post(trace_path, json={**query, "revision": 2}).json()["items"]
        assert (
            client.post(trace_path, json={"by": "reference", "value": "partial"}).status_code == 400
        )
        answer = client.post(
            path + "/inquiry",
            json={
                "question": "合同要求曝光多少秒？",
                "expected_revision": 1,
                "expected_seq": view["seq"],
            },
        ).json()
        assert answer["answered"] and answer["sources"] and "2.0" in answer["answer"]
        assert not any(k in json.dumps(answer) for k in keys.values())
        change = {
            "expected_revision": 1,
            "operator": "复核",
            "reason": "据约调整",
            "rules": {"version": "updated", "min_duration_ms": 250},
        }
        assert client.post(path + "/revisions", json=change).json()["revision"] == 2
        assert client.post(path + "/revisions", json=change).status_code == 409
        assert len(client.get(path + "/revisions").json()) == 2
        assert not client.post(ROOT + "/verify", json=pub).json()["current"]
        assert client.get(path + "/acceptance").json()["state"] == "stale"
        outdated = client.post(trace_path, json=query).json()["items"][0]
        assert outdated["status"] == "stale" and not outdated["current"]
        assert not outdated["package"]["current"] and outdated["decision_state"] == "accepted"


def _preview_request():
    return {
        "operator": "reviewer",
        "reason": "按示例条款演练",
        "expected_revision": 1,
        "expected_seq": 0,
        "rules": {"version": "example-q2", "min_duration_ms": 137},
        "rates": [
            {
                "price": "0.000100",
                "start_ms": 0,
                "end_ms": 2100,
                "currency": "CNY",
                "scenario": True,
            }
        ],
    }


def _terms_for(job):
    return {
        "contract_id": "fixture",
        "video_id": job["video_id"],
        "brand_id": "x",
        "party_a": {"id": "alpha", "name": "甲方"},
        "party_b": {"id": "beta", "name": "乙方"},
        "metric": "effective_seconds",
        "condition": "gte",
        "minimum_seconds": "1.25",
    }


def test_preview_is_read_only_deterministic_and_binds_reason_operator_rates(client, tmp_path):
    client.app.state.football.models = _Models()
    path, item = _wait(client, _post(client, _video(tmp_path), "clip.avi"))
    url = path + "/revisions"
    body = _preview_request()

    def preview(**update):
        return client.post(url + "/preview", json={**body, **update})

    reply = preview()
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert "no-store" in reply.headers["cache-control"]
    assert result == preview().json()
    assert result["report"]["rules"]["min_duration_ms"] == 137
    assert result["report"]["rates"][0]["price"] == "0.000100"
    assert result["job_id"] == item["id"] and result["expected_seq"] == 0
    assert preview(expected_revision=2).status_code == 409
    assert preview(expected_seq=1).status_code == 409
    assert preview(expected_seq=False).status_code == 422
    assert preview(preview_sha256="0" * 64).status_code == 422
    assert preview(operator="").status_code == 422
    assert preview(rates=[*body["rates"], *body["rates"]]).status_code == 400
    assert client.get(path + "/detail").json() == item
    approved = {**body, "preview_sha256": result["preview_sha256"]}
    for change in [
        {"operator": "other"},
        {"reason": "other"},
        {"rates": []},
        {"rules": {"version": "another"}},
        {"preview_sha256": "0" * 64},
        {"expected_seq": None},
    ]:
        assert client.post(url, json={**approved, **change}).status_code == 409
    assert client.get(path + "/detail").json() == item
    saved = client.post(url, json=approved)
    assert saved.status_code == 200, saved.text
    result2 = saved.json()
    assert result2["report"] == result["report"]
    assert result2["revision"] == 2 and len(result2["exports"]) == 2
    assert client.post(url, json=approved).status_code == 409
    assert client.get(path + "/report?revision=1").json() == item["report"]


def test_revision_cannot_race_a_change_in_contract(client, tmp_path, monkeypatch):
    service = client.app.state.football
    service.models = _Models()
    path, item = _wait(client, _post(client, _video(tmp_path), "clip.avi"))
    body = _preview_request()
    preview = client.post(path + "/revisions/preview", json=body).json()
    revise = service.store.revise

    def changed(*args, **kwargs):
        service.acceptance.save_terms(
            item["id"], terms=_terms_for(item), expected_revision=1, expected_seq=0
        )
        return revise(*args, **kwargs)

    monkeypatch.setattr(service.store, "revise", changed)
    submitted = client.post(
        path + "/revisions", json={**body, "preview_sha256": preview["preview_sha256"]}
    )
    assert submitted.status_code == 409, submitted.text
    assert client.get(path + "/acceptance").json()["seq"] == 1
    assert client.get(path + "/detail").json()["revision"] == 1
    assert client.get(path + "/report").json() == item["report"]
    assert len(client.get(path + "/revisions").json()) == 1
    assert client.post(path + "/revisions/preview", json=body).status_code == 409


def test_preview_requires_operator_before_reading_body(client, monkeypatch):
    key = secrets.token_urlsafe(30)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_AUTH_ENABLED", "1")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_READ_KEY", key)
    url = ROOT + "/jobs/" + "0" * 32 + "/revisions/preview"
    assert client.post(url, content=b"broken").status_code == 401
    assert client.post(url, content=b"broken", headers={"X-API-Key": key}).status_code == 403


def test_private_lookup_accepts_read_role_before_parsing_and_never_echoes(client, monkeypatch):
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_AUTH_ENABLED", "1")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_READ_KEY", key)
    read = {"X-API-Key": key}
    endpoints = {
        ROOT + "/trace": {"by": "contract_id", "value": "empty-2026"},
        ROOT + "/jobs/" + "0" * 32 + "/inquiry": {"question": "任务进度如何"},
    }
    for url, body in endpoints.items():
        assert client.post(url, content=b"invalid").status_code == 401
        assert (
            client.post(
                url, json=body, headers={**read, "origin": "https://invalid.example"}
            ).status_code
            == 403
        )
        assert client.post(url + "?question=private", json=body, headers=read).status_code == 400
        assert client.post(url, content=b"{}", headers=read).status_code == 400
        typed = {**read, "content-type": "application/json"}
        for invalid in [b"{", b"[]", b'{"question":"x","question":"y"}', b"\xff"]:
            assert client.post(url, content=invalid, headers=typed).status_code == 422
        assert client.post(url, content=b" " * 8193, headers=typed).status_code == 413
        bad = client.post(url, json={**body, "extra": key}, headers=read)
        assert bad.status_code == 422 and key not in bad.text
        ok = client.post(url, json=body, headers=read)
        if url.endswith("/trace"):
            assert ok.status_code == 200 and ok.json() == {"items": [], "truncated": False}
            assert "no-store" in ok.headers["cache-control"]
        else:
            assert ok.status_code == 404
    for body in [
        {"by": "id", "value": "a"},
        {"by": "reference", "value": "a", "limit": True},
        {"by": "sha256", "value": "x", "revision": 0},
        {"by": "job_id", "value": "a", "limit": 51},
    ]:
        assert client.post(ROOT + "/trace", json=body, headers=read).status_code == 422


def test_inquiries_bind_report_and_do_not_mutate_task(client, tmp_path):
    client.app.state.football.models = _Models()
    path, item = _wait(client, _post(client, _video(tmp_path), "clip.avi"))

    def ask(q, **kw):
        return client.post(path + "/inquiry", json={"question": q, **kw})

    for q in [
        "任务进度如何",
        "证据缺口有哪些？",
        "曝光时长是多少？",
        "报告有哪些限制？",
        "曝光规则是什么？",
        "最近有哪些事件？",
        "签认状态如何？",
    ]:
        response = ask(q, expected_revision=1, expected_seq=0)
        assert response.status_code == 200, response.text
        reply = response.json()
        assert reply["job_id"] == item["id"] and reply["revision"] == 1 and reply["seq"] == 0
        assert reply["answer"] and ("no-store" in response.headers["cache-control"])
        if reply["answered"]:
            assert reply["sources"] and all(
                set(c) == {"field", "excerpt", "revision", "seq"} for c in reply["sources"]
            )
        if q.startswith("曝光时长"):
            assert reply["answered"] and reply["intent"] == "exposure"
    assert ask("任务进度如何", expected_revision=2).status_code == 409
    assert ask("任务进度如何", expected_seq=1).status_code == 409
    secret = "private-test-phrase"
    denied = ask("取消任务并发布" + secret)
    assert denied.status_code == 200 and not denied.json()["answered"]
    assert not denied.json()["sources"] and secret not in denied.text
    for q in ["", "超" * 121, 12]:
        assert ask(q).status_code == 422
    assert client.get(path + "/detail").json() == item

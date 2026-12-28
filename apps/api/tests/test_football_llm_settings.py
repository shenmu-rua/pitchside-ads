"""隔离工作区与模拟服务。仅在 Windows 上执行真正的当前用户加密往返。"""

import json
import os
import secrets

import pytest
from fastapi.testclient import TestClient

from pitchside_ads.common import paths
from pitchside_api import football_llm_store as store
from pitchside_api import football_services as services
from pitchside_api.app import create_app
from pitchside_api.errors import ApiError

ROUTE = "/api/v1/football/llm-settings"
TEST = ROUTE + "/test"
URL = "https://chat.example.invalid/v1/chat/completions"
SETTINGS = {"url": URL, "model": "example-model"}
EMPTY = {"url": "", "model": "", "source": "none", "has_key": False}


@pytest.fixture(autouse=True)
def offline(workspace, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("PITCHSIDE_FOOTBALL_"):
            monkeypatch.delenv(name)

    def block(*args, **kwargs):
        pytest.fail("测试不可连接外部服务")

    monkeypatch.setattr(services, "_send_json", block)


@pytest.fixture
def credential():
    return secrets.token_urlsafe(24)


def env(monkeypatch, key):
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_ENABLED", "1")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_URL", URL)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_MODEL", SETTINGS["model"])
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_LLM_KEY", key)


def draft(token=None):
    return services.analysis_draft(
        {"observed_ms": 11, "known_ms": 1, "unknown_ms": 3, "board_visible_ms": 6, "brands": []},
        job_id="sample",
        revision=1,
        seq=0,
        approve_llm=token is not None,
        approval_token=token,
    )


def test_settings_are_native_admin_only_and_redacted(client, monkeypatch, credential, caplog):
    admin, operator = secrets.token_urlsafe(18), secrets.token_urlsafe(18)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_AUTH_ENABLED", "1")
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_ADMIN_KEY", admin)
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_OPERATE_KEY", operator)
    for method, path in (("GET", ROUTE), ("PUT", ROUTE), ("POST", TEST), ("DELETE", ROUTE)):
        assert client.request(method, path).status_code == 401
        assert client.request(method, path, headers={"X-API-Key": operator}).status_code == 403
        for k, v in [
            ("Origin", "http://testserver"),
            ("Referer", "http://testserver/"),
            ("Sec-Fetch-Site", "same-origin"),
        ]:
            assert (
                client.request(method, path, headers={"X-API-Key": admin, k: v}).status_code == 403
            )
    client.headers["X-API-Key"] = admin
    response = client.get(ROUTE)
    assert response.json() == EMPTY and "no-store" in response.headers["cache-control"]
    assert client.get(ROUTE + "?ignored=0").status_code == 400
    for bad in [
        {"key": credential},
        {**SETTINGS, "key": credential, "extra": True},
        {**SETTINGS, "key": credential, "url": "http://chat.example.invalid"},
        {**SETTINGS, "key": credential, "model": credential},
        {**SETTINGS, "key": admin},
        {**SETTINGS, "key": None},
        {**SETTINGS, "key": credential, "url": URL + "?key=" + credential},
    ]:
        response = client.put(ROUTE, json=bad)
        assert response.status_code in {400, 422}
        assert credential not in response.text and admin not in response.text
    assert credential not in caplog.text and admin not in caplog.text
    assert client.get(ROUTE).json() == EMPTY


def test_probe_does_not_save_echo_or_forward_keys_to_other_targets(client, monkeypatch, credential):
    env(monkeypatch, credential)
    actions = []
    reply = {"role": "assistant", "content": "OK"}

    def record(config, payload, deadline, limit):
        actions.append((config, payload))
        return json.dumps({"choices": [{"finish_reason": "stop", "message": reply}]}).encode()

    monkeypatch.setattr(services, "_send_json", record)
    assert client.get(ROUTE).json() == {**SETTINGS, "has_key": True, "source": "environment"}
    for target in (URL + "/new", URL.replace("chat.", "other.")):
        changed = {**SETTINGS, "url": target, "key": None}
        assert client.post(TEST, json=changed).status_code == 400
        assert client.put(ROUTE, json=changed).status_code == 400
    assert actions == []
    checks = client.post(TEST, json={**SETTINGS, "model": "candidate"})
    assert checks.json()["ok"] and credential not in checks.text
    assert actions == [
        (
            ("chat.example.invalid", "/v1/chat/completions", credential),
            {
                "model": "candidate",
                "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                "stream": False,
            },
        )
    ]
    assert not store._path().exists()
    assert client.get(ROUTE).json()["model"] == SETTINGS["model"]
    reply["content"] = credential
    bad = client.post(TEST, json=SETTINGS)
    assert not bad.json()["ok"] and credential not in bad.text
    monkeypatch.setattr(services, "_send_json", lambda *args: None)
    assert not client.post(TEST, json=SETTINGS).json()["ok"]


@pytest.mark.skipif(os.name != "nt", reason="当前用户 DPAPI 仅适用于 Windows")
def test_windows_encrypted_restart_delete_and_approval_invalidation(
    workspace, monkeypatch, credential
):
    path = store._path()
    assert not path.exists()
    with TestClient(create_app()) as c:
        assert c.get(ROUTE).json() == EMPTY
        saved = c.put(ROUTE, json={**SETTINGS, "key": credential})
        assert saved.status_code == 200, saved.text
        assert saved.json() == {**SETTINGS, "source": "saved", "has_key": True}
    encrypted = path.read_bytes()
    assert encrypted and credential.encode() not in encrypted and URL.encode() not in encrypted
    assert list(path.parent.iterdir()) == [path]
    env(monkeypatch, secrets.token_urlsafe(24))
    with TestClient(create_app()) as c:
        assert c.get(ROUTE).json() == saved.json()
        assert store.read() == (URL, SETTINGS["model"], credential)
        assert c.put(ROUTE, json={**SETTINGS, "model": "other"}).json()["model"] == "other"
        assert store.read() == (URL, "other", credential)
        previous = draft()["approval_token"]
        assert (
            c.put(
                ROUTE, json={**SETTINGS, "model": "other", "key": secrets.token_urlsafe(24)}
            ).status_code
            == 200
        )
        with pytest.raises(ApiError) as exc:
            draft(previous)
        assert exc.value.status == 409
        copied = workspace.parent / "other"
        paths.init_workspace(copied)
        with monkeypatch.context() as m:
            m.setenv(paths.ENV_HOME, str(copied))
            copied_path = store._path()
            copied_path.parent.mkdir(parents=True, exist_ok=True)
            copied_path.write_bytes(encrypted)
            assert c.get(ROUTE).status_code == 503
            assert not draft()["ready"]
        assert c.delete(ROUTE).json()["source"] == "environment"
        assert not path.exists()


def test_corrupted_configuration_preserves_local_preview(client, monkeypatch, credential):
    env(monkeypatch, credential)
    path = store._path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"corrupt")
    assert client.get(ROUTE).status_code == 503
    result = draft()
    assert result["mode"] == "local" and result["reason"] == "unavailable"
    assert not result["ready"] and result["approval_token"] is None
    assert client.delete(ROUTE).json()["source"] == "environment"
    assert draft()["ready"]


def test_missing_workspace_cannot_trigger_environment_fallback(tmp_path, monkeypatch, credential):
    env(monkeypatch, credential)
    missing = tmp_path / "missing"
    monkeypatch.setenv(paths.ENV_HOME, str(missing))
    result = draft()
    assert result["mode"] == "local" and not result["ready"] and not missing.exists()


@pytest.mark.skipif(os.name != "nt", reason="当前用户 DPAPI 仅适用于 Windows")
def test_failed_write_preserves_previous_configuration(client, monkeypatch, credential):
    prior = client.put(ROUTE, json={**SETTINGS, "key": credential})
    assert prior.status_code == 200
    before = store._path().read_bytes()

    def fail(path, data):
        assert credential.encode() not in data
        raise OSError("test: insufficient space")

    monkeypatch.setattr(store, "atomic_write_bytes", fail)
    response = client.put(ROUTE, json={**SETTINGS, "model": "replacement"})
    assert response.status_code == 503 and credential not in response.text
    assert store._path().read_bytes() == before
    assert client.get(ROUTE).json() == prior.json()

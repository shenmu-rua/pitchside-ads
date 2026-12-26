"""离线授权验证。所有密钥均为测试时构造的占位字符串。"""

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from odp_api import football_services as services
from odp_api.errors import ApiError, install_error_handlers

PREFIX = "ODP_FOOTBALL_"
ROLES = ("read", "operate", "admin")


def _key(role):
    return f"fixture-{role}-" + "T" * 24


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    for var in (
        "AUTH_ENABLED",
        "READ_KEY",
        "OPERATE_KEY",
        "ADMIN_KEY",
        "ASSIST_ENABLED",
        "ASSIST_URL",
        "ASSIST_KEY",
    ):
        monkeypatch.delenv(PREFIX + var, raising=False)


def _auth(monkeypatch):
    monkeypatch.setenv(PREFIX + "AUTH_ENABLED", "true")
    for role in ROLES:
        monkeypatch.setenv(PREFIX + role.upper() + "_KEY", _key(role))


def _request(*, peer="127.0.0.1", host="127.0.0.1:8000", headers=()):
    pairs = [(b"host", host.encode())] if host is not None else []
    return Request(
        {
            "type": "http",
            "scheme": "http",
            "method": "POST",
            "path": "/",
            "query_string": b"",
            "client": (peer, 5533) if peer else None,
            "server": ("127.0.0.1", 8000),
            "headers": [*pairs, *[(k.encode(), v.encode("latin1")) for k, v in headers]],
        }
    )


def test_disabled_default_and_testclient_dependency(monkeypatch):
    app = FastAPI()
    install_error_handlers(app)
    access = Depends(services.require_role("admin"))

    @app.post("/")
    def protected(role: str = access):
        return {"role": role}

    with TestClient(app) as client:
        assert client.post("/").json() == {"role": "admin"}
        assert client.post("/", headers={"Origin": "https://untrusted.invalid"}).status_code == 403
        _auth(monkeypatch)
        assert client.post("/").status_code == 401
        assert client.post("/", headers={"X-API-Key": _key("read")}).status_code == 403
        assert client.post("/", headers={"X-API-Key": _key("admin")}).json() == {"role": "admin"}
    query_only = _request()
    query_only.scope["query_string"] = ("api_key=" + _key("admin")).encode()
    with pytest.raises(ApiError) as exc:
        services.authorize(query_only)
    assert exc.value.status == 401


@pytest.mark.parametrize(
    ("peer", "host", "origin"),
    [
        ("127.0.0.2", "localhost", "http://localhost:80"),
        ("::1", "[::1]:7000", "http://[::1]:7000"),
        ("::ffff:127.0.0.1", "127.0.0.1:8000", "http://127.0.0.1:8000"),
    ],
)
def test_same_origin_and_native_clients(peer, host, origin):
    assert services.authorize(_request(peer=peer, host=host), "admin") == "admin"
    headers = [
        ("origin", origin),
        ("referer", origin + "/report?page=1"),
        ("sec-fetch-site", "same-origin"),
    ]
    assert services.authorize(_request(peer=peer, host=host, headers=headers)) == "admin"


@pytest.mark.parametrize(
    "bad",
    [
        {"peer": None},
        {"peer": "192.0.2.1"},
        {"peer": "localhost"},
        {"peer": "testclient", "host": "testserver"},
        {"host": None},
        {"host": "testserver"},
        {"host": "0.0.0.0:8000"},
        {"host": "other.invalid"},
        {"host": "localhost@127.0.0.1:8000"},
        {"host": "localhost:0"},
        {"host": "localhost:bad"},
        {"headers": [("host", "localhost")]},
        {"headers": [("origin", "null")]},
        {"headers": [("origin", "https://127.0.0.1:8000")]},
        {"headers": [("origin", "http://127.0.0.1:7000")]},
        {"headers": [("origin", "http://127.0.0.1:8000/ignored")]},
        {"headers": [("origin", "http://127.0.0.1:8000"), ("origin", "https://other.invalid")]},
        {"headers": [("referer", "http://other.invalid/form")]},
        {"headers": [("sec-fetch-site", "same-site")]},
        {"headers": [("sec-fetch-site", "cross-site")]},
        {"headers": [("x-forwarded-for", "127.0.0.1")]},
        {"headers": [("forwarded", "for=127.0.0.1")]},
    ],
)
def test_off_does_not_remove_origin_checks(bad):
    with pytest.raises(ApiError) as exc:
        services.authorize(_request(**bad))
    assert exc.value.status == 403


@pytest.mark.parametrize("actual", ROLES)
@pytest.mark.parametrize("required", ROLES)
def test_role_matrix(monkeypatch, actual, required):
    _auth(monkeypatch)
    request = _request(headers=[("x-api-key", _key(actual))])
    if ROLES.index(actual) >= ROLES.index(required):
        assert services.authorize(request, required) == actual
    else:
        with pytest.raises(ApiError) as exc:
            services.authorize(request, required)
        assert exc.value.status == 403


@pytest.mark.parametrize(
    "bad",
    [
        {"AUTH_ENABLED": "maybe"},
        {"AUTH_ENABLED": ""},
        {"AUTH_ENABLED": "true"},
        {"AUTH_ENABLED": "1", "READ_KEY": ""},
        {"AUTH_ENABLED": "1", "READ_KEY": "too-short"},
        {"AUTH_ENABLED": "1", "READ_KEY": _key("read"), "ADMIN_KEY": _key("read")},
        {"AUTH_ENABLED": "1", "READ_KEY": _key("read"), "ADMIN_KEY": "x" * 513},
        {"AUTH_ENABLED": "1", "READ_KEY": _key("read") + " "},
    ],
)
def test_bad_configuration_is_not_anonymous(monkeypatch, bad):
    for key, value in bad.items():
        monkeypatch.setenv(PREFIX + key, value)
    with pytest.raises(ApiError) as exc:
        services.authorize(_request(headers=[("x-api-key", _key("read"))]))
    assert exc.value.status == 503
    assert not services.service_status()["auth_ready"]
    assert "fixture" not in str(exc.value)


def test_never_echo_or_use_ambiguous_credentials(monkeypatch, caplog, capsys):
    monkeypatch.setenv(PREFIX + "AUTH_ENABLED", "yes")
    monkeypatch.setenv(PREFIX + "READ_KEY", _key("read"))
    assert services.authorize(_request(headers=[("x-api-key", _key("read"))])) == "read"
    for headers in (
        [],
        [("x-api-key", _key("other"))],
        [("cookie", "key=" + _key("read"))],
        [("authorization", "Bearer " + _key("read"))],
        [("x-api-key", _key("read"))] * 2,
    ):
        with pytest.raises(ApiError) as exc:
            services.authorize(_request(headers=headers))
        assert exc.value.status in (401, 403)
        assert "fixture" not in str(exc.value)
    assert "fixture" not in str(services.service_status()) + str(capsys.readouterr()) + caplog.text
    with pytest.raises(ApiError):
        services.require_role("unknown")

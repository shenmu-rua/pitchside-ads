"""离线授权验证。所有密钥均为测试时构造的占位字符串。"""

import json
import threading
from time import monotonic
from types import SimpleNamespace
from typing import ClassVar

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from pitchside_api import football_services as services
from pitchside_api.errors import ApiError, install_error_handlers

PREFIX = "PITCHSIDE_FOOTBALL_"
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
        "LLM_ENABLED",
        "LLM_KEY",
        "LLM_URL",
        "LLM_MODEL",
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


TRANSPORT = services._PublicHTTPS
FACTS = {
    "observed_ms": 12000,
    "board_visible_ms": 9000,
    "known_ms": 8000,
    "unknown_ms": 1000,
    "brand_count": 2,
}
REPORT = {
    **FACTS,
    "brand_count": 992,
    "video_id": "internal-video",
    "title": "internal-title",
    "brands": [{"brand_id": "internal-1"}, {"brand_id": "internal-2"}],
    "evidence": ["internal-path"],
    "reviews": [{"reviewer": "internal-name"}],
    "rates": {"internal-1": 2345678},
    "path": "internal-source",
}
ORDER = list(reversed(FACTS))
BODY = json.dumps({"order": ORDER}).encode()


def _enable(monkeypatch):
    monkeypatch.setenv(PREFIX + "ASSIST_ENABLED", "on")
    monkeypatch.setenv(PREFIX + "ASSIST_KEY", _key("external"))
    monkeypatch.setenv(PREFIX + "ASSIST_URL", "https://summary.example.invalid:443/api/order")


@pytest.fixture(autouse=True)
def fake_https(monkeypatch):
    class Connection:
        sent: ClassVar[list] = []
        connections: ClassVar[list] = []
        body = BODY
        status = 200
        headers: ClassVar[dict] = {"Content-Type": "application/json; charset=utf-8"}
        length = 0

        def __init__(self, host, deadline):
            self.sock = self
            self.host = host
            self.connections.append((host, deadline))

        def connect(self):
            pass

        def settimeout(self, value):
            assert 0 < value <= (25.0 if self.host == "chat.example.invalid" else 4.0)

        def request(self, method, path, body, headers):
            self.sent.append((method, path, json.loads(body), headers))

        def getresponse(self):
            return self

        def getheader(self, name, default=None):
            return self.headers.get(name, default)

        def read(self, n):
            assert n == (32769 if self.host == "chat.example.invalid" else 2049)
            return self.body[:n]

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(services, "_PublicHTTPS", Connection)
    return Connection


def _enable_llm(monkeypatch):
    monkeypatch.setenv(PREFIX + "LLM_ENABLED", "1")
    monkeypatch.setenv(PREFIX + "LLM_URL", "https://chat.example.invalid/v1/chat/completions")
    monkeypatch.setenv(PREFIX + "LLM_MODEL", "demo")
    monkeypatch.setenv(PREFIX + "LLM_KEY", _key("llm"))


def _draft(token=None, report=REPORT):
    return services.analysis_draft(
        report,
        job_id="internal-job",
        revision=1,
        seq=0,
        approve_llm=token is not None,
        approval_token=token,
    )


def test_llm_edits_require_preview_of_exact_text(monkeypatch, fake_https, workspace):
    _enable_llm(monkeypatch)
    args = dict(job_id="internal-job", revision=1, seq=0, edit="精简语气", previous="待改写文字")
    preview = services.analysis_draft(REPORT, **args, approve_llm=False, approval_token=None)
    auth = dict(approve_llm=True, approval_token=preview["approval_token"])
    for key in ("edit", "previous"):
        with pytest.raises(ApiError):
            services.analysis_draft(REPORT, **{**args, key: "已变化"}, **auth)
    assert not fake_https.connections
    services.analysis_draft(REPORT, **args, **auth)
    submitted = fake_https.sent[0][2]["messages"]
    assert json.loads(submitted[-1]["content"]) == {
        "edit": args["edit"],
        "previous": args["previous"],
    }


def test_llm_configuration_and_local_fallback(monkeypatch, fake_https, workspace):
    assert _draft()["reason"] == "disabled"
    _enable_llm(monkeypatch)
    _auth(monkeypatch)
    _enable(monkeypatch)
    for name, value in (
        ("KEY", ""),
        ("KEY", _key("admin")),
        ("KEY", _key("external")),
        ("MODEL", ""),
        ("MODEL", _key("llm")),
        ("URL", "https://localhost/"),
        ("URL", "http://chat.example.invalid"),
        ("URL", "https://chat.example.invalid?key=x"),
    ):
        with monkeypatch.context() as m:
            m.setenv(PREFIX + "LLM_" + name, value)
            result = _draft()
            assert result["reason"] == "unavailable" and not result["ready"]
            assert result["model"] is result["provider_host"] is result["approval_token"] is None
            assert result["facts"] == FACTS and "重叠" in result["text"]
    with pytest.raises(ApiError):
        _draft(report={**REPORT, "known_ms": True})
    preview = _draft()
    with pytest.raises(ApiError):
        _draft(preview["approval_token"], {**REPORT, "known_ms": 123})
    assert not fake_https.connections
    fake_https.status = 429
    assert _draft(preview["approval_token"])["reason"] == "error"
    method, path, body, headers = fake_https.sent[0]
    assert method == "POST" and path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer " + _key("llm")
    assert json.loads(body["messages"][1]["content"]) == FACTS and "internal" not in str(body)


@pytest.mark.parametrize(
    "content",
    [
        None,
        " ",
        "累计达标 100%",
        _key("llm"),
        "https://redirect.invalid",
        "\ud800",
        "请复核" * 1100,
    ],
)
def test_llm_rejects_untrusted_responses(monkeypatch, fake_https, content, workspace):
    _enable_llm(monkeypatch)
    preview = _draft()
    fake_https.body = json.dumps(
        {
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ]
        }
    ).encode()
    result = _draft(preview["approval_token"])
    assert result == {**preview, "reason": "invalid"}


def test_independent_switches_and_single_use_confirmation(monkeypatch, fake_https):
    assert services.service_status() == {
        "auth_enabled": False,
        "auth_ready": False,
        "assist_enabled": False,
        "assist_ready": False,
    }
    local = services.assist_report(REPORT, approved=True)
    assert local["mode"] == "local" and local["reason"] == "disabled"
    assert local["order"] == list(FACTS)
    assert local["lines"] == [
        "观测时长为 12000 毫秒。",
        "广告牌可见时长为 9000 毫秒。",
        "已识别品牌时长为 8000 毫秒。",
        "未识别品牌时长为 1000 毫秒。",
        "品牌数量为 2 个。",
    ]
    _auth(monkeypatch)
    assert services.assist_report(REPORT, approved=True) == local
    monkeypatch.setenv(PREFIX + "AUTH_ENABLED", "no")
    _enable(monkeypatch)
    assert services.service_status() == {
        "auth_enabled": False,
        "auth_ready": False,
        "assist_enabled": True,
        "assist_ready": True,
    }
    assert services.authorize(_request()) == "admin"
    for approval in (False, None, 1, "true"):
        assert services.assist_report(REPORT, approved=approval)["reason"] == "not_approved"
    assert not fake_https.connections
    result = services.assist_report(REPORT, approved=True)
    assert result == {
        "mode": "external",
        "reason": "ok",
        "order": ORDER,
        "lines": list(reversed(local["lines"])),
    }
    assert services.assist_report(REPORT)["mode"] == "local"
    assert len(fake_https.connections) == 1
    assert fake_https.connections[0][0] == "summary.example.invalid"
    assert fake_https.sent == [
        (
            "POST",
            "/api/order",
            {"facts": FACTS},
            {
                "Authorization": "Bearer " + _key("external"),
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Connection": "close",
            },
        )
    ]
    assert not any(v in str(result) for v in ("internal", "fixture", "992", "2345678"))


@pytest.mark.parametrize(
    "var,value",
    [
        ("ASSIST_ENABLED", "maybe"),
        ("ASSIST_KEY", ""),
        ("ASSIST_KEY", None),
        ("ASSIST_KEY", _key("read")),
        ("ASSIST_KEY", _key("external") + "\r\n"),
        ("ASSIST_URL", None),
        ("ASSIST_URL", "http://a.invalid/"),
        ("ASSIST_URL", "https://localhost/"),
        ("ASSIST_URL", "https://a.localhost/"),
        ("ASSIST_URL", "https://127.0.0.1/"),
        ("ASSIST_URL", "https://[::1]/"),
        ("ASSIST_URL", "https://user:key@a.invalid"),
        ("ASSIST_URL", "https://a.invalid/path?q=secret"),
        ("ASSIST_URL", "https://a.invalid/path#secret"),
        ("ASSIST_URL", "https://a.invalid:8080"),
        ("ASSIST_URL", "https://a.invalid//other.invalid/"),
        ("ASSIST_URL", "https://a.invalid/\n"),
        ("ASSIST_URL", "https://a.invalid/../order"),
    ],
)
def test_external_fails_closed_before_connect(monkeypatch, fake_https, var, value):
    _auth(monkeypatch)
    _enable(monkeypatch)
    if value is None:
        monkeypatch.delenv(PREFIX + var)
    else:
        monkeypatch.setenv(PREFIX + var, value)
    assert services.authorize(_request(headers=[("x-api-key", _key("admin"))])) == "admin"
    assert not services.service_status()["assist_ready"]
    assert services.assist_report(REPORT, approved=True)["reason"] == "unavailable"
    assert not fake_https.connections


@pytest.mark.parametrize(
    "field,value",
    [
        ("observed_ms", None),
        ("board_visible_ms", False),
        ("known_ms", 1.25),
        ("unknown_ms", -1),
        ("known_ms", 2**53),
        ("brands", {}),
        ("brands", "text"),
    ],
)
def test_incomplete_or_invalid_input_never_sent(monkeypatch, fake_https, field, value):
    _enable(monkeypatch)
    invalid = {**REPORT, field: value}
    local = services.assist_report(invalid, approved=True)
    assert local["reason"] == "invalid"
    assert ("brand_count" if field == "brands" else field) not in local["order"]
    assert services.assist_report({}, approved=True)["lines"] == []
    assert not fake_https.connections


@pytest.mark.parametrize(
    "body",
    [
        b"{}",
        b"null",
        b"[]",
        b"\xff",
        b"[" * 1010 + b"]" * 1010,
        b'{"order":[],"order":' + json.dumps(ORDER).encode() + b"}",
        json.dumps({"order": ORDER, "text": _key("external")}).encode(),
        json.dumps({"order": ORDER, "known_ms": 999}).encode(),
        *[
            json.dumps({"order": order}).encode()
            for order in [
                ORDER[:4],
                [*ORDER, "anything"],
                [*ORDER[:4], ORDER[0]],
                [*ORDER[:4], 12],
                [*ORDER[:4], True],
                [*ORDER[:4], {}],
                [*ORDER[:4], "observed_ms "],
                [*ORDER[:4], "品牌超过 999 个"],
                dict.fromkeys(ORDER, 1),
                None,
                123,
            ]
        ],
    ],
)
def test_response_whitelist_and_fixed_summary(monkeypatch, fake_https, body):
    local = services.assist_report(REPORT)
    _enable(monkeypatch)
    fake_https.body = body
    assert services.assist_report(REPORT, approved=True) == {**local, "reason": "invalid"}
    assert len(fake_https.sent) == 1


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("status", 301),
        ("status", 302),
        ("status", 307),
        ("status", 308),
        ("status", 403),
        ("status", 500),
        ("headers", {}),
        ("headers", {"Content-Type": "text/plain"}),
        ("headers", {"Content-Type": "application/json", "Content-Encoding": "gzip"}),
        ("body", BODY + b" " * 2049),
        ("length", 2),
    ],
)
def test_no_retry_redirect_or_oversized_response(monkeypatch, fake_https, attribute, value):
    local = services.assist_report(REPORT)
    _enable(monkeypatch)
    setattr(fake_https, attribute, value)
    assert services.assist_report(REPORT, approved=True) == {**local, "reason": "error"}
    assert len(fake_https.sent) == 1


def test_no_leaks_on_transport_error(monkeypatch, capsys, caplog):
    _enable(monkeypatch)
    _auth(monkeypatch)

    def failure(config, *args):
        raise OSError(str(config))

    monkeypatch.setattr(services, "_post", failure)
    result = services.assist_report(REPORT, approved=True)
    assert result["reason"] == "error"
    exposed = str(result) + str(services.service_status()) + str(capsys.readouterr()) + caplog.text
    assert not any(token in exposed for token in ("fixture", "summary.example.invalid", "internal"))


def test_deadline_and_limit_outstanding_workers(monkeypatch):
    _enable(monkeypatch)
    calls = []
    release = threading.Event()
    slot = threading.BoundedSemaphore()
    monkeypatch.setattr(services, "_SLOT", slot)
    monkeypatch.setattr(services, "_ASSIST_TIMEOUT", 0.05)

    def slow(*args):
        calls.append(1)
        release.wait(2)
        return BODY

    monkeypatch.setattr(services, "_post", slow)
    try:
        start = monotonic()
        assert services.assist_report(REPORT, approved=True)["reason"] == "error"
        assert services.assist_report(REPORT, approved=True)["reason"] == "error"
        assert monotonic() - start < 1.5
    finally:
        release.set()
    assert slot.acquire(timeout=1)
    slot.release()
    assert calls == [1]


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "192.168.0.20",
        "169.254.169.254",
        "10.0.0.1",
        "100.64.0.1",
        "0.0.0.0",
        "::1",
        "::ffff:127.0.0.1",
        "fe80::1",
        "fc00::1",
        "ff02::1",
        "224.0.0.2",
    ],
)
def test_reject_private_and_mixed_resolution(monkeypatch, address):
    def resolve(*args, **kwargs):
        return [(2, 1, 6, "", ("8.8.8.8", 443)), (2, 1, 6, "", (address, 443))]

    resolver = SimpleNamespace(getaddrinfo=resolve, SOCK_STREAM=1)
    monkeypatch.setattr(services, "socket", resolver)
    with pytest.raises(ValueError):
        TRANSPORT.connect(SimpleNamespace(host="fixture.invalid"))


def test_dns_pinning_keeps_tls_hostname_and_prevents_late_connect(monkeypatch):
    calls = []

    def resolve(host, port, **kwargs):
        calls.append(("dns", host, port))
        return [(2, 1, 6, "", ("8.8.8.8", 443))]

    class Wire:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, value):
            assert 0 < value <= 1

        def connect(self, endpoint):
            calls.append(("connect", endpoint))

        def wrap_socket(self, wire, server_hostname):
            calls.append(("tls", server_hostname))
            return wire

    resolver = SimpleNamespace(getaddrinfo=resolve, SOCK_STREAM=1, socket=lambda *args: Wire())
    monkeypatch.setattr(services, "socket", resolver)
    connection = SimpleNamespace(host="fixture.invalid", deadline=monotonic() + 1, tls=Wire())
    TRANSPORT.connect(connection)
    assert calls == [
        ("dns", "fixture.invalid", 443),
        ("connect", ("8.8.8.8", 443)),
        ("tls", "fixture.invalid"),
    ]
    connection.deadline = monotonic() - 1
    with pytest.raises(TimeoutError):
        TRANSPORT.connect(connection)
    assert sum(step[0] == "connect" for step in calls) == 1

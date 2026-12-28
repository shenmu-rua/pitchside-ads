"""出错响应的格式与数据库的结构版本（M2：FR-W10、第 8 节）。"""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from pitchside_api import routes
from pitchside_api.app import API_PREFIX, create_app
from pitchside_api.db import SCHEMA_VERSION, Database, DatabaseError


def test_unknown_path_and_bad_parameters_are_json(client):
    """没有的接口、参数格式不对：一样是 {message, hint}。"""
    missing = client.get(f"{API_PREFIX}/nothing-here")
    assert missing.status_code == 404 and "/api/v1/nothing-here" in missing.json()["message"]
    bad = client.put(f"{API_PREFIX}/models/current", json={"backend": "demo"})
    assert bad.status_code == 422
    assert bad.json()["message"] == "请求参数不对：ref：缺少这一项"
    assert bad.json()["hint"]


def test_unexpected_error_hides_the_stack(workspace, monkeypatch, caplog):
    """程序缺陷：500，只说后端出错，堆栈写进日志，不交给浏览器。"""

    def broken(current):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(routes, "model_infos", broken)
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        response = client.get(f"{API_PREFIX}/models")
    assert response.status_code == 500
    assert response.json() == {
        "message": "后端出错：RuntimeError",
        "hint": "完整的出错信息在后端的日志里（var/api/logs/）",
    }
    assert "secret internals" in caplog.text


def test_error_responses_are_documented():
    """接口文档里写明出错时的响应格式：前端据此生成出错的类型。"""
    from pitchside_api.app import openapi_document

    doc = openapi_document()
    put = doc["paths"]["/api/v1/models/current"]["put"]["responses"]
    assert put["409"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorBody")
    assert put["422"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorBody")


def test_new_database_gets_the_current_schema(tmp_path):
    """新建的数据库直接是当前的结构版本，四张表都在；再打开一次不会重建。"""
    db = Database(tmp_path / "app.db")
    assert db.version == SCHEMA_VERSION
    with db.connect() as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"records", "batches", "batch_items", "settings"} <= tables
    db.set_setting("k", "v")
    assert Database(tmp_path / "app.db").get_setting("k") == "v"


def test_newer_database_is_refused(tmp_path):
    """数据库比程序新：拒绝打开，不悄悄改表。"""
    path = tmp_path / "app.db"
    Database(path)
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(DatabaseError, match="结构版本"):
        Database(path)


def test_damaged_database_is_explained(tmp_path):
    """不是数据库文件：说明打不开，提示先把文件挪走。"""
    path = tmp_path / "app.db"
    path.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(DatabaseError) as info:
        Database(path)
    assert "挪到别处" in info.value.hint

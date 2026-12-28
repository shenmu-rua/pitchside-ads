"""健康检查与应用骨架（M1）。"""

from importlib.metadata import version

from pitchside_api.app import API_PREFIX, main, openapi_document


def test_health_reports_versions(client):
    """health 返回 ok、两个版本号；还没有模型时 current_model 为空。"""
    body = client.get(f"{API_PREFIX}/health").json()
    assert body["status"] == "ok"
    assert body["version"] == version("pitchside-api")
    assert body["core_version"] == version("pitchside-ads")
    assert body["current_model"] is None
    assert body["limits"] == {
        "max_image_bytes": 10 * 1024 * 1024,
        "max_batch_images": 500,
        "max_batch_bytes": 1024 * 1024 * 1024,
    }


def test_every_path_starts_with_api_v1():
    """IF-APP-01：所有接口以 /api/v1/ 开头；接口文档也在这个前缀下。"""
    paths = openapi_document()["paths"]
    assert paths
    assert all(p.startswith("/api/v1/") for p in paths)


def test_openapi_command_needs_no_workspace(tmp_path, monkeypatch):
    """生成接口文档不需要工作区：前端在没有工作区的电脑上也能生成类型。"""
    monkeypatch.setenv("PITCHSIDE_HOME", str(tmp_path / "nowhere"))
    out = tmp_path / "openapi.json"
    assert main(["openapi", "--out", str(out)]) == 0
    assert '"/api/v1/health"' in out.read_text(encoding="utf-8")


def test_missing_workspace_is_explained(tmp_path, monkeypatch, caplog):
    """找不到工作区时不启动，日志里有说明和提示（不是一大段堆栈）。"""
    monkeypatch.setenv("PITCHSIDE_HOME", str(tmp_path / "nowhere"))
    assert main([]) == 1
    assert "pitchside-workspace.yaml" in caplog.text


def test_web_pages_are_served_next_to_the_api(workspace, tmp_path):
    """--web：同一个进程提供前端页面；/api/ 下没有的接口仍是 JSON 的 {message, hint}。"""
    from fastapi.testclient import TestClient

    from pitchside_api.app import create_app
    from pitchside_api.config import ApiConfig

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<div id=app></div>", encoding="utf-8")
    with TestClient(create_app(ApiConfig(web_dir=dist))) as client:
        assert "id=app" in client.get("/").text
        assert client.get(f"{API_PREFIX}/health").json()["status"] == "ok"
        missing = client.get(f"{API_PREFIX}/nothing")
        assert missing.status_code == 404 and missing.json()["hint"]


def test_web_dir_without_build_is_explained(workspace, tmp_path, caplog):
    """--web 指向还没构建的目录：不启动，提示先 npm run build。"""
    assert main(["--web", str(tmp_path)]) == 1
    assert "npm run build" in caplog.text

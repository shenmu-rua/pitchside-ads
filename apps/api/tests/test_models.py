"""模型列表与切换（M2：FR-W3、FR-W9）。"""

import importlib.util

from fastapi.testclient import TestClient

from pitchside_api.app import API_PREFIX, create_app

NEW, OLD, BARE = "20261214-120000-cccc", "20261214-100000-aaaa", "20261214-110000-bbbb"


def start():
    return TestClient(create_app())


def test_simulated_training_is_not_selected_automatically(workspace, make_model):
    from pitchside_ads.models.card import write_card

    real = make_model(OLD, predictor="api-stub", aliases=())
    synthetic = make_model(NEW, aliases=())
    synthetic.simulated = True
    write_card(workspace / "runs" / synthetic.ref, synthetic)
    with start() as client:
        current = client.get(f"{API_PREFIX}/health").json()["current_model"]
        assert current["ref"] == real.ref


def test_startup_loads_newest_model_with_thresholds_once(workspace, make_model):
    """没有上次的选择时，取模型列表里第一个阈值齐全的（新的在前）；只加载一次。"""
    make_model(OLD, aliases=())
    make_model(BARE, thresholds={"helmet": 0.5}, aliases=())  # 更新，但阈值不齐
    with start() as client:
        current = client.get(f"{API_PREFIX}/health").json()["current_model"]
        assert current["ref"] == f"helmet/train/{OLD}"
        assert current["thresholds"] == {"helmet": 0.5, "head": 0.5}
        assert current["alarm_class"] == "head" and current["alarm_class_known"]
        for _ in range(3):
            client.get(f"{API_PREFIX}/models")
        assert client.app.state.pitchside.detector.loads == 1


def test_list_shows_why_a_model_cannot_be_chosen(workspace, make_model):
    """阈值不齐的模型看得到、不能选，写明原因和办法；当前模型有标记。"""
    make_model(OLD, aliases=("helmet-prod",))
    make_model(BARE, thresholds={"helmet": 0.5}, aliases=())
    with start() as client:
        models = client.get(f"{API_PREFIX}/models").json()
    assert [m["ref"] for m in models] == [f"helmet/train/{BARE}", f"helmet/train/{OLD}"]
    bare, ready = models
    assert not bare["thresholds_ready"] and not bare["selectable"]
    assert "head" in bare["reason"] and "apply-thresholds" in bare["reason"]
    assert ready["selectable"] and ready["is_current"] and ready["current_backend"] == "demo"
    assert ready["aliases"] == ["helmet-prod"] and ready["metrics"] == {"mAP50": 0.777}
    assert ready["backends"] == [{"name": "demo", "available": True, "reason": None}]


def test_listing_does_not_read_weights(workspace, make_model):
    """列模型只读模型说明：权重文件不在也照样列出（不加载权重，NFR-PERF-02）。"""
    make_model(OLD)
    (workspace / "runs/helmet/train" / OLD / "framework/weights/best.pt").unlink()
    with start() as client:
        assert len(client.get(f"{API_PREFIX}/models").json()) == 1


def test_switch_is_remembered_across_restarts(workspace, make_model):
    """切换之后，重启仍用它（FR-W3：上次选择的）。"""
    make_model(OLD, aliases=("helmet-old",))
    make_model(NEW, aliases=("helmet-new",))
    with start() as client:
        assert client.get(f"{API_PREFIX}/health").json()["current_model"]["ref"].endswith(NEW)
        response = client.put(f"{API_PREFIX}/models/current", json={"ref": "helmet-old"})
        assert response.status_code == 200
        assert response.json()["ref"] == f"helmet/train/{OLD}"
    with start() as client:
        assert client.get(f"{API_PREFIX}/health").json()["current_model"]["ref"].endswith(OLD)


def test_model_without_thresholds_is_refused_with_409(workspace, make_model):
    """阈值不齐的模型不能选：409，说明缺哪个类别、提示怎么选阈值；当前模型不变。"""
    make_model(OLD)
    make_model(BARE, thresholds={"helmet": 0.5}, aliases=())
    with start() as client:
        response = client.put(f"{API_PREFIX}/models/current", json={"ref": f"helmet/train/{BARE}"})
        assert response.status_code == 409
        body = response.json()
        assert "head" in body["message"] and "apply-thresholds" in body["hint"]
        assert client.get(f"{API_PREFIX}/health").json()["current_model"]["ref"].endswith(OLD)


def test_unknown_model_is_404_with_hint(workspace, make_model):
    """找不到模型：核心库的 ModelNotFoundError 转成 404，说明和提示原样带出。"""
    make_model(OLD)
    with start() as client:
        response = client.put(f"{API_PREFIX}/models/current", json={"ref": "no-such-model"})
    assert response.status_code == 404
    assert "no-such-model" in response.json()["message"]
    assert "helmet-demo-n" in response.json()["hint"]


def test_backend_that_is_not_installed_is_refused(workspace, make_model, monkeypatch):
    """后端依赖没装：列表里标为不可用并说明怎么装；切换返回 409。装了 ultralytics 的电脑上也按没装来测。"""
    real = importlib.util.find_spec

    def without_ultralytics(name, *args):
        return None if name == "ultralytics" else real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", without_ultralytics)
    make_model(OLD)
    make_model(NEW, predictor="ultralytics", aliases=())
    with start() as client:
        info = next(m for m in client.get(f"{API_PREFIX}/models").json() if m["ref"].endswith(NEW))
        assert not info["selectable"] and "ultralytics" in info["backends"][0]["reason"]
        assert (
            client.put(f"{API_PREFIX}/models/current", json={"ref": info["ref"]}).status_code == 409
        )
        response = client.put(
            f"{API_PREFIX}/models/current", json={"ref": f"helmet/train/{OLD}", "backend": "onnx"}
        )
        assert response.status_code == 409 and "demo" in response.json()["hint"]


def test_no_model_at_all(workspace):
    """一个模型都没有时照常启动，当前模型为空，模型列表为空。"""
    with start() as client:
        assert client.get(f"{API_PREFIX}/health").json()["current_model"] is None
        assert client.get(f"{API_PREFIX}/models").json() == []


def test_alarm_class_option_is_remembered(workspace, make_model):
    """启动参数改了告警类别会被记住；不在模型类别表里时 alarm_class_known 为假。"""
    from pitchside_api.config import ApiConfig

    make_model(OLD)
    with TestClient(create_app(ApiConfig(alarm_class="person"))) as client:
        current = client.get(f"{API_PREFIX}/health").json()["current_model"]
        assert current["alarm_class"] == "person" and not current["alarm_class_known"]
    with start() as client:
        assert client.get(f"{API_PREFIX}/health").json()["current_model"]["alarm_class"] == "person"

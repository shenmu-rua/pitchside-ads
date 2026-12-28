"""推理配置：段名写错提示相近的名字；队列必须有上限；阈值从模型说明读，配置可以逐类覆盖，都没有就报错。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.infer.config import (
    Part,
    load_infer_config,
    parse_infer_config,
    resolve_thresholds,
)
from pitchside_ads.models.card import ModelCard

GOOD = {
    "source": {"type": "folder", "params": {"path": "pics"}},
    "model": "helmet-prod",
    "backend": "onnx",
    "outputs": [{"type": "json"}, "images"],
    "pipeline": {"threads": True, "mode": "realtime", "queue_size": 2},
}


def parse(**changes):
    return parse_infer_config({**GOOD, **changes}, name="site03", where="configs/infer/site03.yaml")


def test_config_is_read():
    """帧源、输出写成 {type, params} 或者只写名字；流水线参数。"""
    config = parse()
    assert config.source == Part("folder", {"path": "pics"}) and config.outputs == (
        Part("json"),
        Part("images"),
    )
    assert (config.pipeline.threads, config.pipeline.mode, config.pipeline.queue_size) == (
        True,
        "realtime",
        2,
    )
    assert config.to_dict()["outputs"] == [
        {"type": "json", "params": {}},
        {"type": "images", "params": {}},
    ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"ouputs": []}, "是不是想写 outputs"),
        ({"pipeline": {"queue_size": 0}}, "队列必须有上限"),
        ({"pipeline": {"mode": "fast"}}, "只能是 offline、realtime"),
        ({"thresholds": {"helmet": 1.5}}, "0～1"),
    ],
)
def test_mistakes_are_explained(changes, message):
    """写错的地方：说清楚是哪里、怎么改。"""
    with pytest.raises(ConfigError) as info:
        parse(**changes)
    assert message in info.value.message + info.value.hint


CARD = ModelCard(
    "helmet/train/1",
    "m",
    "yolo11n",
    "detect",
    ["helmet", "head"],
    320,
    "helmet@1",
    "fp",
    {},
    {},
    thresholds={"helmet": 0.52, "head": 0.05},
)


def test_thresholds_come_from_the_model_card():
    """阈值从模型说明读；配置可以逐类覆盖。"""
    assert resolve_thresholds(CARD, {}) == {"helmet": 0.52, "head": 0.05}
    assert resolve_thresholds(CARD, {"head": 0.2}) == {"helmet": 0.52, "head": 0.2}


def test_no_threshold_is_made_up():
    """模型说明里没有、配置里也没写：报错并提示先选阈值，不悄悄用一个 0.5。"""
    bare = ModelCard(
        "helmet/train/1",
        "m",
        "yolo11n",
        "detect",
        ["helmet", "head"],
        320,
        "helmet@1",
        "fp",
        {},
        {},
    )
    with pytest.raises(ConfigError) as info:
        resolve_thresholds(bare, {"helmet": 0.5})
    assert "head" in info.value.message and "--apply-thresholds" in info.value.hint
    with pytest.raises(ConfigError, match="模型没有的类别"):
        resolve_thresholds(CARD, {"vest": 0.5})


def test_missing_config_lists_existing_ones(workspace):
    """配置不存在：列出已有的推理配置。"""
    folder = workspace / "configs" / "infer"
    folder.mkdir(parents=True)
    (folder / "site03.yaml").write_text(
        "source: {type: folder, params: {path: pics}}\nmodel: m\n", encoding="utf-8"
    )
    assert load_infer_config("site03").model == "m"
    with pytest.raises(ConfigError) as info:
        load_infer_config("site04")
    assert "site03" in info.value.hint

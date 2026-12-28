"""预测器表：模型用哪个预测器由模型说明决定；缺依赖、没写明时给出提示。"""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.predictor import PREDICTORS, PredictorUnavailableError, load_predictor


def test_predictor_table_runs_fail_fast():
    """预测是前后衔接的一步：预测器表是流水线执行。"""
    assert PREDICTORS.kind == "预测器" and PREDICTORS.mode == "fail_fast"


def test_model_without_a_predictor_needs_one_named(make_model):
    """模型说明里没有写预测器（D5 训练的模型）：报错，提示用 --predictor 指定。"""
    card = make_model("20261214-100000-aaaa")
    with pytest.raises(PredictorUnavailableError) as info:
        load_predictor(find_model(card.ref))
    assert "--predictor" in info.value.hint


def test_predictor_params_are_checked(make_model, monkeypatch):
    """预测器的参数按函数签名校验：写错了提示相近的名字。"""
    monkeypatch.setattr(PREDICTORS, "_entries", dict(PREDICTORS._entries))

    @PREDICTORS.register("echo", description="演示用")
    class Echo:
        def __init__(self, model, *, conf: float = 0.25):
            self.conf = conf

        def predict(self, images):
            return [[] for _ in images]

    card = make_model("20261214-100000-aaaa")
    assert load_predictor(find_model(card.ref), "echo", conf=0.5).conf == 0.5
    with pytest.raises(ConfigError) as info:
        load_predictor(find_model(card.ref), "echo", cnf=0.5)
    assert "是不是想写 conf" in info.value.hint

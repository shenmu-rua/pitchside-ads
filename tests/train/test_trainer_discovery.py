"""验证插件间有继承关系时，直接导入实现和从注册表开始的结果相同。"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "first", ["registry", "trainers.board_union", "trainers.board_union_refine"]
)
def test_trainer_discovery_is_independent_of_entry_point(first):
    # 已经导入过的模块会掩盖循环依赖，须在新解释器中验证。
    code = f"""
import sys
import pitchside_ads.train.{first}
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers.board_union import BoardUnionTrainer
from pitchside_ads.train.trainers.board_union_refine import BoardRefinementTrainer
assert TRAINERS.broken == {{}}, TRAINERS.broken
assert TRAINERS.get("board-union") is BoardUnionTrainer
assert TRAINERS.get("board-refine") is BoardRefinementTrainer
assert not ({{"torch", "ultralytics", "mlflow"}} & sys.modules.keys())
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)

"""训练器：一个训练器一个文件，用 @TRAINERS.register 登记。"""

# 先初始化表，再执行具体训练器。直接导入基类时，依赖它的插件也能拿到完整定义。
from pitchside_ads.train.registry import TRAINERS as TRAINERS

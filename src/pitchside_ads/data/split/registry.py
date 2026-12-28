"""划分方法表 SPLITTERS。方法写在 methods/ 包里，一种方法一个文件；导入本模块时自动导入它们。"""

from pitchside_ads.common.registry import Registry, import_all

# 名字 → 划分函数 (samples: list[Sample], *, 可配置参数…) -> dict[样本身份, 份]
SPLITTERS = Registry("划分方法")

import_all(
    "pitchside_ads.data.split.methods", into=SPLITTERS
)  # 放在最后：表已经建好，各方法才能登记进来

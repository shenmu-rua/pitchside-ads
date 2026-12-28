"""转换用到的注册表：读取器表 READERS、写出器表 WRITERS。

通用的注册表实现在基础层（common/registry.py）；这两张具体的表属于数据转换，所以定义在这里。
读取器写在 readers/ 包里、写出器写在 writers/ 包里，一种格式一个文件；导入本模块时自动导入它们。
"""

from pitchside_ads.common.registry import Registry, import_all

READERS = Registry("读取器")  # 名字 → 读取函数 (src: Path, *, missing_label: str) -> SourceData
# 名字 → 写出函数 (samples, out: Path, *, classes, images: Path, task: str) -> list[str]
WRITERS = Registry("写出器")

import_all(
    "pitchside_ads.data.convert.readers", into=READERS
)  # 放在最后：表已经建好，各模块才能登记进来
import_all("pitchside_ads.data.convert.writers", into=WRITERS)

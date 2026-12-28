"""yaml_valid：导出的 data.yaml 是否合法。后置、轻检查。

data.yaml 由程序生成，按理不会出错；可正因为“按理不会”，出错时才最难发现。这里逐项核对：
字段齐全；类别数、类别名与数据集配置一致；路径都是相对路径，而且都存在。
"""

from __future__ import annotations

from collections.abc import Iterator

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.data.core.model import PARTS
from pitchside_ads.data.validate.registry import Context, Exported, check
from pitchside_ads.data.validate.report import Issue

DATA_YAML = "data.yaml"


@check(
    "yaml_valid",
    description="data.yaml 字段齐全、类别一致、路径存在",
    cost="light",
    gate="post",
    codes=("bad_data_yaml",),
)
class YamlValid:
    """核对导出目录里的 data.yaml。"""

    def inspect(self, exported: Exported, ctx: Context) -> Iterator[Issue]:
        """每发现一处不对，报一个错误。"""
        path = exported.folder / DATA_YAML
        if not path.is_file():
            yield _bad(f"找不到 {DATA_YAML}")
            return
        try:
            data = read_yaml(path)
        except PitchsideError as exc:
            yield _bad(f"{DATA_YAML} 读不出来：{exc.message}")
            return
        missing = [k for k in (*PARTS, "nc", "names") if k not in data]
        if missing:
            yield _bad(f"{DATA_YAML} 缺少字段：{'、'.join(missing)}")
        if "path" in data:
            yield _bad(f"{DATA_YAML} 不应写 path：训练框架会把相对的 path 当成当前工作目录")
        if data.get("names") != list(ctx.classes) or data.get("nc") != len(ctx.classes):
            yield _bad(
                f"{DATA_YAML} 的类别与数据集配置不一致：nc={data.get('nc')}，names={data.get('names')}"
            )
        for part in PARTS:
            rel = data.get(part)
            if isinstance(rel, str) and (rel.startswith("/") or ":" in rel):
                yield _bad(f"{DATA_YAML} 里 {part} 写成了绝对路径：{rel}")
            elif isinstance(rel, str) and not (exported.folder / rel).is_dir():
                yield _bad(f"{DATA_YAML} 里 {part} 指向的目录不存在：{rel}")


def _bad(message: str) -> Issue:
    return Issue("yaml_valid", "bad_data_yaml", "error", message)

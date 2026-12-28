"""运行查询：直接扫描运行目录，不维护索引（ADR 0010）。

运行目录本身就是唯一的事实来源。目前规模下扫描几百个 run.json 只要几毫秒，
不值得为此维护一份可能和实际目录不一致的索引。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from pitchside_ads.common.errors import FileFormatError, RunNotFoundError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.paths import get_workspace, runs_dir
from pitchside_ads.common.run import RUN_FILE

logger = logging.getLogger(__name__)


def list_runs(
    *, dataset: str | None = None, stage: str | None = None, status: str | None = None
) -> list[dict[str, Any]]:
    """列出运行，新的在前。

    Args:
        dataset: 只看这个数据集的运行；不属于任何数据集的运行用 "_workspace"。
        stage: 只看这个阶段的运行。
        status: 只看这个状态的运行：running、succeeded、failed、interrupted。

    Returns:
        每次运行的 run.json 内容，另外加一个 "dir" 字段：运行目录相对工作区的路径。
    """
    base = runs_dir()
    if not base.is_dir():
        return []
    root = get_workspace()
    runs: list[dict[str, Any]] = []
    for path in base.glob(f"*/*/*/{RUN_FILE}"):  # runs/<数据集>/<阶段>/<运行编号>/run.json
        try:
            info = read_json(path)
        except FileFormatError as exc:  # 一个坏文件不影响列出其他运行
            logger.warning("跳过损坏的运行记录：%s", exc.message)
            continue
        if dataset is not None and path.parts[-4] != dataset:
            continue
        if stage is not None and info.get("stage") != stage:
            continue
        if status is not None and info.get("status") != status:
            continue
        info["dir"] = path.parent.relative_to(root).as_posix()
        runs.append(info)
    runs.sort(key=lambda r: r.get("run_id", ""), reverse=True)  # 编号以时间开头：倒序即新的在前
    return runs


def find_run(key: str) -> dict[str, Any]:
    """按完整引用、运行编号或编号前缀找到唯一的一次运行。

    Args:
        key: 例如 "_workspace/init/20261214-101500-9b2e"、"20261214-101500-9b2e" 或 "20261214-1015"。

    Raises:
        RunNotFoundError: 一个都找不到，或者前缀匹配到了多个。
    """
    runs = list_runs()
    exact = [r for r in runs if key in (r.get("ref"), r.get("run_id"))]
    if len(exact) == 1:
        return exact[0]
    matches = exact or [
        r for r in runs if r.get("run_id", "").startswith(key) or r.get("ref", "").startswith(key)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RunNotFoundError(
            f"找不到运行“{key}”",
            hint="用 pitchside runs list 查看全部运行；可以写完整引用、运行编号或编号的前几位",
        )
    examples = "、".join(r["ref"] for r in matches[:3])
    raise RunNotFoundError(
        f"“{key}”匹配到 {len(matches)} 次运行", hint=f"多写几位编号，或写完整引用，例如 {examples}"
    )


RUN_REF = re.compile(r"^[^/@]+/[^/@]+/\d{8}-\d{6}-[0-9a-f]{4}$")  # 数据集/阶段/运行编号


def latest_run(*, dataset: str, stage: str) -> dict[str, Any] | None:
    """某个数据集某个阶段最近一次成功的运行；没有时返回 None。

    必须指定数据集：在所有运行里按时间找“最近一次训练”，可能拿到另一个数据集的模型。
    """
    found = list_runs(dataset=dataset, stage=stage, status="succeeded")
    return found[0] if found else None


@dataclass
class LineageNode:
    """来源链上的一个节点。

    Attributes:
        name: 它在下游运行的 inputs 里叫什么，例如 "model"；起点为空。
        value: 输入的值：运行引用、数据集版本、指纹……
        record: 它是一次运行时，那次运行的 run.json；否则为 None。
        children: 它自己的输入。
    """

    name: str
    value: str
    record: dict[str, Any] | None = None
    children: list[LineageNode] = field(default_factory=list)


def lineage(key: str) -> LineageNode:
    """沿着 inputs 一层层往上走，得到完整的来源链（ADR 0025）。

    每次运行的 inputs 记着它用了什么：评估记着模型，模型（训练运行）记着数据集版本和生成它的数据处理运行，
    数据处理运行记着原始数据的指纹。值是运行引用的，继续往上找；其余的（版本编号、指纹）就是叶子。

    Raises:
        RunNotFoundError: 起点找不到。
    """
    start = find_run(key)
    return _node("", start["ref"], start, set())


def _node(name: str, ref: str, record: dict[str, Any], seen: set[str]) -> LineageNode:
    node = LineageNode(name, ref, record)
    seen = seen | {ref}
    for child, value in (record.get("inputs") or {}).items():
        value = str(value)
        if RUN_REF.match(value) and value not in seen:
            try:
                node.children.append(_node(child, value, find_run(value), seen))
                continue
            except RunNotFoundError:  # 上游的运行被清理了：照样显示引用，只是不能再往上走
                pass
        node.children.append(LineageNode(child, value))
    return node

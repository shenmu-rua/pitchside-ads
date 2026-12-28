"""导入足球标注时共用的身份、坐标和形状校验。"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import PurePosixPath

from pitchside_ads.data.convert.scan import Scan, identity
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import DECIMALS, Box, Sample, check_sample_id

CSV_COLUMNS = ("image", "label", "x1", "y1", "x2", "y2")
DOTA_BOX_INDEX = "pitchside-dota-hbb.json"


class ImageIndex:
    """只在扫描到的图片里配对，不按标注给出的外部路径打开文件。"""

    def __init__(self, found: Scan) -> None:
        self.images = found.images
        self.tails: dict[str, list[str]] = defaultdict(list)
        for name in self.images:
            parts = name.split("/")
            for start in range(len(parts)):
                self.tails["/".join(parts[start:])].append(name)

    def resolve(self, text: str, where: str) -> str:
        name = text.replace("\\", "/")
        try:
            if ":" in name or "\x00" in name:
                raise ValueError
            check_sample_id(name)
        except ValueError:
            raise AnnotationError(f"{where}：图片名必须是本地相对路径") from None
        key = identity(PurePosixPath(name))
        if key in self.images:
            return key
        matches = self.tails.get(key, [])
        if len(matches) != 1:
            why = "图片重名，需写相对路径" if matches else "找不到图片"
            raise AnnotationError(f"{where}：{why} {name}")
        return matches[0]


def coordinate(raw: object, where: str) -> float:
    """有限数字才可转换，禁止 JSON 里的布尔值充当坐标。"""
    try:
        if isinstance(raw, bool) or not isinstance(raw, str | float | int):
            raise ValueError
        value = float(raw)
        if math.isfinite(value):
            return value
    except (ValueError, OverflowError):
        pass
    raise AnnotationError(f"{where}：坐标必须是有限数字")


def box_from_vertices(vertices: tuple[float, ...], where: str) -> Box:
    """四角可以是透视梯形，必须依次围成严格凸四边形，保留输入方向和首点。"""
    if len(vertices) != 8 or not all(math.isfinite(x) for x in vertices):
        raise AnnotationError(f"{where}：需要四个有限角点")
    v = tuple(round(x, DECIMALS) for x in vertices)
    xs, ys = v[::2], v[1::2]
    # 在 0.01 像素整数网格上判定，避免浮点舍入把共线点误判为凸。
    try:
        points = [
            (round(x * 10**DECIMALS), round(y * 10**DECIMALS)) for x, y in zip(xs, ys, strict=True)
        ]
    except OverflowError:
        raise AnnotationError(f"{where}：角点数值过大") from None
    turns = []
    for i, (x, y) in enumerate(points):
        ax, ay = points[i - 1]
        bx, by = points[(i + 1) % 4]
        turns.append((x - ax) * (by - y) - (y - ay) * (bx - x))
    if min(turns) <= 0 <= max(turns):
        raise AnnotationError(f"{where}：四角退化、凹陷或顺序交叉")
    return Box(min(xs), min(ys), max(xs), max(ys))


def corners(b: Box) -> tuple[float, ...]:
    """水平框以顺时针四角写入 DOTA。"""
    return (b.x1, b.y1, b.x2, b.y1, b.x2, b.y2, b.x1, b.y2)


def check_export(samples: list[Sample], classes: tuple[str, ...]) -> None:
    """同一目标格式内避免路径碰撞，类别不得越过配置清单。"""
    seen = set()
    for s in samples:
        if ":" in s.id or s.id.casefold() in seen or identity(PurePosixPath(s.id)) != s.id:
            raise AnnotationError(f"样本身份有歧义或重复：{s.id}")
        seen.add(s.id.casefold())
        if s.status == "labeled" and not s.objects:
            raise AnnotationError(f"{s.id}：已标注却没有目标，请先确认状态")
        for obj in s.objects:
            if obj.cls not in classes or not obj.cls.strip():
                raise AnnotationError(f"{s.id}：类别“{obj.cls}”不在类别表或为空")
            if (
                not all(math.isfinite(v) for v in obj.box.to_list())
                or min(obj.box.width, obj.box.height) <= 0
            ):
                raise AnnotationError(f"{s.id}：框退化或包含非有限值")

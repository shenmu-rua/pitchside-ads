"""在原帧坐标中复核区域几何。复用栏面插件的连续掩膜积分，不更改候选判定。"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import fsum, isclose, isfinite

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.naming import NAME_RE
from pitchside_ads.football.registry import STAGES


def _require(ok, message):
    if not ok:
        raise ConfigError(message)


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _twice(points):
    return sum(_cross(points[0], points[i - 1], points[i]) for i in range(2, len(points)))


def _clip(points, convex):
    """按凸剪裁窗的各边裁切。凹多边形被分为多块时，沿窗边反向重走的路径在积分中相消。"""
    for i, b in enumerate(convex):
        if len(points) < 3:
            return []
        a = convex[i - 1]
        result = []
        last = points[-1]
        left = _cross(a, b, last)
        for point in points:
            right = _cross(a, b, point)
            if (left >= 0) != (right >= 0):
                t = left / (left - right)
                result.append(tuple(last[k] + t * (point[k] - last[k]) for k in (0, 1)))
            if right >= 0:
                result.append(point)
            last, left = point, right
        points = result
    return points


def _intersects(a, b, c, d):
    # 包含端点接触和非相邻的共线重叠。
    if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k]) for k in (0, 1)):
        return False
    return _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


def _polygon(raw):
    _require(isinstance(raw, list) and 3 <= len(raw) <= 64, "每个区域需要 3 至 64 个依次相连的顶点")
    points = []
    for p in raw:
        _require(
            isinstance(p, list)
            and len(p) == 2
            and all(type(v) in (int, float) and 0 <= v <= 1 for v in p),
            "画面坐标须为 [0,1] 内两个有限数",
        )
        # 登记规则用十进制有理数，严格区分共边和有面积的细小交叠。
        points.append(tuple(Fraction(str(v)) for v in p))
    n = len(points)
    _require(
        len(set(points)) == n
        and all(_cross(points[i - 2], points[i - 1], p) for i, p in enumerate(points)),
        "区域顶点重复或相邻三点共线",
    )
    for i, j in combinations(range(n), 2):
        if j - i not in (1, n - 1):
            _require(
                not _intersects(points[i - 1], points[i], points[j - 1], points[j]),
                "区域边界自交或自接触",
            )
    signed = _twice(points)
    _require(signed, "区域面积为零")
    return points if signed > 0 else points[::-1]


def _common_twice(left, right):
    """用有向三角形扇分解第二个任意简单多边形。凹口处负向部分扣回。"""
    if any(
        max(p[k] for p in left) <= min(p[k] for p in right)
        or max(p[k] for p in right) <= min(p[k] for p in left)
        for k in (0, 1)
    ):
        return 0
    total = 0
    for i in range(2, len(right)):
        triangle = [right[0], right[i - 1], right[i]]
        signed = _twice(triangle)
        if signed:
            sign = 1 if signed > 0 else -1
            total += sign * _twice(_clip(left, triangle[::sign]))
    return total


@dataclass(frozen=True, slots=True)
class Layout:
    width: int
    height: int
    polygons: dict
    signs: dict
    areas: dict


def _prepare(rules: dict) -> Layout:
    _require(
        type(rules) is dict
        and set(rules) == {"schema", "version", "width", "height", "regions"}
        and rules["schema"] == "football-frame-regions-v1"
        and isinstance(rules["version"], str)
        and NAME_RE.fullmatch(rules["version"]),
        "区域规则须提供明确的版本、原帧尺寸和多边形清单",
    )
    w, h = rules["width"], rules["height"]
    _require(
        all(type(n) is int and n > 0 for n in (w, h)) and w * h <= 64_000_000,
        "区域规则须绑定正整数宽高，单帧最多 6400 万像素",
    )
    zones = rules["regions"]
    _require(isinstance(zones, list) and 1 <= len(zones) <= 32, "需要 1 至 32 个画面区域")
    shapes, signs = {}, {}
    for row in zones:
        _require(
            type(row) is dict
            and set(row) == {"id", "mode", "points"}
            and isinstance(row["id"], str)
            and NAME_RE.fullmatch(row["id"])
            and row["id"] not in ("full", "effective")
            and row["id"] not in shapes
            and row["mode"] in ("include", "exclude"),
            "区域标识、模式或字段无效",
        )
        key = row["id"]
        shapes[key] = _polygon(row["points"])
        signs[key] = 1 if row["mode"] == "include" else -1
    _require(sum(map(len, shapes.values())) <= 256, "一次登记最多 256 个顶点")
    included = {key for key, v in signs.items() if v > 0}
    excluded = shapes.keys() - included
    contained = set()
    for a, b in combinations(shapes, 2):
        shared = _common_twice(shapes[a], shapes[b])
        if not shared:
            continue
        _require(signs[a] != signs[b], "同类区域只能共边或共点，不能重叠")
        omit = a if a in excluded else b
        _require(shared == _twice(shapes[omit]), "排除区跨界，请沿纳入区边界拆分")
        contained.add(omit)
    _require(not included or excluded == contained, "每个排除区须完整落入一个纳入区")
    signs = {"full": int(not included), **signs}
    polygons = {"full": [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]}
    areas = {"full": w * h}
    for key, points in shapes.items():
        polygons[key] = [(float(x * w), float(y * h)) for x, y in points]
        areas[key] = float(_twice(points) * w * h / 2)
        _require(
            areas[key] > 0 and isclose(_twice(polygons[key]) / 2, areas[key], rel_tol=1e-8),
            "区域超出当前画面坐标精度",
        )
    areas["effective"] = max(0.0, fsum(areas[k] * s for k, s in signs.items()))
    return Layout(w, h, polygons, signs, areas)


def _total(values, layout):
    """相同基线、纳入与排除规则用于栏面和候选。只容许积分舍入误差。"""
    total = fsum(s * values[k] for k, s in layout.signs.items())
    high = min(values["full"], layout.areas["effective"])
    tolerance = 1e-8 * max(1.0, values["full"])
    _require(-tolerance <= total <= high + tolerance, "有效区域面积与未分区值不符")
    values["effective"] = max(0.0, min(high, total))


def _visible(mask, polygon, area):
    import numpy as np

    from pitchside_ads.football.plugins.board_logos import _coverage

    if not area:
        return 0.0
    return _coverage(mask, np.asarray(polygon, dtype=np.float64), area) * area


def _candidate(layout, mask, item, index, number):
    import cv2

    from pitchside_ads.eval.logo_obb import _quad

    allowed = ("low_coverage", "outside_frame", "tile_edge", "too_small", "duplicate")
    _require(
        isinstance(item, dict)
        and item.get("id") == f"frame:{index}:logo:{number}"
        and isinstance(item.get("quad"), list)
        and len(item["quad"]) == 8
        and all(type(v) in (int, float) and isfinite(v) for v in item["quad"])
        and type(item.get("coverage")) in (int, float)
        and 0 <= item["coverage"] <= 1
        and isinstance(item.get("reasons"), list)
        and all(v in allowed for v in item["reasons"]),
        "候选帧号、四角坐标、历史覆盖率或拒绝原因错误",
    )
    q = _quad(item["quad"])
    area = cv2.contourArea(q)
    convex = q.tolist()
    if _twice(convex) < 0:
        convex.reverse()
    outside = any(not (0 <= x <= layout.width and 0 <= y <= layout.height) for x, y in convex)
    _require(outside == ("outside_frame" in item["reasons"]), "候选越界记录与原始四角不符")
    inside, visible = {}, {}
    for name, polygon in layout.polygons.items():
        fragment = _clip(polygon, convex)
        inside[name] = min(area, abs(_twice(fragment)) / 2)
        if mask is not None:
            visible[name] = _visible(mask, fragment, inside[name])
    _total(inside, layout)
    if mask is not None:
        _require(
            isclose(visible["full"] / area, item["coverage"], abs_tol=1e-6, rel_tol=0),
            "候选与未分区栏面掩膜的原始覆盖率不符",
        )
        _total(visible, layout)
    return {
        "id": item["id"],
        "quad": list(item["quad"]),
        "quad_px": area,
        "reasons": list(item["reasons"]),
        "archived_coverage": item["coverage"],
        "regions": {
            name: {
                "quad_in_region_px": px,
                "quad_share": px / area,
                "visible_px": visible.get(name),
                "coverage": visible[name] / area if visible else None,
            }
            for name, px in inside.items()
        },
    }


@STAGES.register(
    "board-regions",
    description="按归档画面分区核对栏面与候选四角的连续交面积",
    requires=("numpy", "cv2"),
    extra="infer",
)
class BoardRegions:
    """每份规则仅登记一次。输入单帧已核验的二值掩膜或明确缺失标记。"""

    prepare = staticmethod(_prepare)

    def __call__(self, layout: Layout, frame: dict, mask) -> dict:
        import numpy as np

        w, h = layout.width, layout.height
        _require(
            all(
                type(frame.get(k)) is int and frame[k] == v
                for k, v in (("width", w), ("height", h))
            ),
            "区域规则与归档画面尺寸不符，请按实际分辨率重新登记",
        )
        count = frame.get("board_pixels")
        _require(
            type(count) is int
            and 0 <= count <= w * h
            and type(frame.get("area_ratio")) in (int, float)
            and isclose(count / (w * h), frame["area_ratio"], abs_tol=1e-6, rel_tol=0)
            and isinstance(frame.get("logos"), list)
            and (count > 0 or not frame["logos"]),
            "原始栏面记录或候选无效",
        )
        areas = {}
        if mask is not None:
            _require(
                isinstance(mask, np.ndarray)
                and mask.shape == (h, w)
                and mask.dtype == bool
                and int(mask.sum()) == count,
                "原始栏面掩膜、尺寸或像素数不符",
            )
            areas["full"] = count
            for name, polygon in layout.polygons.items():
                if name != "full":
                    areas[name] = _visible(mask, polygon, layout.areas[name]) if count else 0.0
            _total(areas, layout)
        objects = [
            _candidate(layout, mask, item, frame["frame_index"], i)
            for i, item in enumerate(frame["logos"])
        ]
        usable = [item for item in objects if not item["reasons"]]
        quad_px = fsum(v["quad_px"] for v in usable)
        values = {}
        for name, px in layout.areas.items():
            measured = areas.get(name)
            mass = fsum(v["regions"][name]["visible_px"] for v in usable) if areas else None
            values[name] = {
                "region_px": px,
                "board_px": measured,
                "board_share": measured / count if count and areas else None,
                "candidate_visible_px": mass if quad_px else None,
                "candidate_coverage": mass / quad_px if quad_px and areas else None,
            }
        return {
            "regions": values,
            "candidates": objects,
            "retained": len(usable),
            "rejected": len(objects) - len(usable),
            "retained_quad_px": quad_px,
        }

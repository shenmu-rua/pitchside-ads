"""统一表示：样本、目标、框（ADR 0013）。

所有格式先读成这里的数据结构，后面的步骤只认它，不需要知道原始数据是什么格式。约定只有一种：

- 坐标是绝对像素，左上角 (x1, y1)、右下角 (x2, y2)，从 0 起算，规范到 0.01 像素；
- 宽高和坐标都按显示方向（EXIF 方向校正之后）；
- 样本身份是图片的相对路径去掉说明用途的目录名，用正斜杠，与格式、与摆法都无关；
- 框人人都有；分割和旋转框另有轮廓，关键点另有点，都是可选的（见 Obj）。

所有类都是 frozen 的：创建之后不能修改。想改一个样本，就创建一个新的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Status = Literal["labeled", "no_objects", "unlabeled"]
PARTS: tuple[str, ...] = ("train", "val", "test")  # 划分的三份：训练、验证、测试
STATUSES: tuple[str, ...] = ("labeled", "no_objects", "unlabeled")  # 已标注、无目标、未标注
DECIMALS = 2  # 坐标保留两位小数（0.01 像素）：同一份数据从不同格式读进来，结果完全相同


def _coord(value: float) -> float:
    """把坐标规范到 0.01 像素。加 0.0 是为了把 -0.0 变成 0.0，免得写进文件时出现 -0.0。"""
    return round(float(value), DECIMALS) + 0.0


@dataclass(frozen=True)
class Box:
    """矩形框：绝对像素，左上 (x1, y1)、右下 (x2, y2)，从 0 起算。

    创建时自动规范到 0.01 像素。不检查框是否越界或退化：那是数据质检的事，这里只负责如实表示。
    """

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            # frozen 类只能这样在初始化时赋值
            object.__setattr__(self, name, _coord(getattr(self, name)))

    @property
    def width(self) -> float:
        """框的宽度。"""
        return round(self.x2 - self.x1, DECIMALS)

    @property
    def height(self) -> float:
        """框的高度。"""
        return round(self.y2 - self.y1, DECIMALS)

    def to_list(self) -> list[float]:
        """写进样本清单的形式：[x1, y1, x2, y2]。"""
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_list(cls, values: list[float]) -> Box:
        """从 [x1, y1, x2, y2] 创建。"""
        x1, y1, x2, y2 = values
        return cls(x1, y1, x2, y2)


@dataclass(frozen=True)
class Obj:
    """图里的一个目标。

    Attributes:
        cls: 类别名（不是编号：编号由数据集配置的类别表决定）。
        box: 框。
        difficult: 难以辨认的目标（来自 VOC 的 difficult）。
        crowd: 一群目标标成一个框（来自 COCO 的 iscrowd）。
        polygons: 轮廓，每个是 (x1, y1, x2, y2, …)。分割标注可以有几块；旋转框是一个 4 点的轮廓，
            存四个角而不存角度：各家工具的角度约定不一样，角点只有一种写法。
        keypoints: 关键点，每个是 (x, y, v)；v 为 0 没有标注、1 标了但被遮挡、2 可见。

    Raises:
        ValueError: 轮廓不足 3 个点、坐标个数不是偶数，或者 v 不是 0、1、2（读取器的缺陷）。
    """

    cls: str
    box: Box
    difficult: bool = False
    crowd: bool = False
    polygons: tuple[tuple[float, ...], ...] = ()
    keypoints: tuple[tuple[float, float, int], ...] = ()

    def __post_init__(self) -> None:
        polygons = tuple(tuple(_coord(v) for v in p) for p in self.polygons)
        if any(len(p) < 6 or len(p) % 2 for p in polygons):
            raise ValueError(f"目标“{self.cls}”的轮廓不对：至少 3 个点，每个点两个数")
        object.__setattr__(self, "polygons", polygons)
        if any(v not in (0, 1, 2) for _, _, v in self.keypoints):
            raise ValueError(f"目标“{self.cls}”的关键点不对：可见性只能是 0、1、2")
        # 没有标注的点坐标没有意义，一律写成 0：同样的标注只有一种写法
        points = tuple(
            (_coord(x), _coord(y), int(v)) if v else (0.0, 0.0, 0) for x, y, v in self.keypoints
        )
        object.__setattr__(self, "keypoints", points)

    def to_dict(self) -> dict[str, Any]:
        """写进样本清单的形式。标记、轮廓、关键点只在有的时候才写，清单短一些，也看得出这个目标有什么。"""
        data: dict[str, Any] = {"cls": self.cls, "box": self.box.to_list()}
        if self.difficult:
            data["difficult"] = True
        if self.crowd:
            data["crowd"] = True
        if self.polygons:
            data["polygons"] = [list(p) for p in self.polygons]
        if self.keypoints:
            data["keypoints"] = [list(p) for p in self.keypoints]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Obj:
        """从样本清单里的一项创建。"""
        return cls(
            cls=data["cls"],
            box=Box.from_list(data["box"]),
            difficult=bool(data.get("difficult", False)),
            crowd=bool(data.get("crowd", False)),
            polygons=tuple(tuple(p) for p in data.get("polygons", ())),
            keypoints=tuple(tuple(p) for p in data.get("keypoints", ())),
        )


@dataclass(frozen=True)
class Sample:
    """一个样本：一张图和它的标注。

    Attributes:
        id: 样本身份：图片的相对路径去掉 images 这类目录名，正斜杠分隔，例如 "site03/cam2_000142.jpg"。
        width: 显示方向的宽（EXIF 校正后）。
        height: 显示方向的高。
        status: "labeled" 已标注、"no_objects" 确认图里没有目标、"unlabeled" 还没有标注。
        objects: 图里的目标；只有已标注的样本才有。

    Raises:
        ValueError: 样本身份写法不对、状态不在三种之内，或者状态与目标不一致（程序缺陷）。
    """

    id: str
    width: int
    height: int
    status: Status
    objects: tuple[Obj, ...] = field(default=())

    def __post_init__(self) -> None:
        # 传进来列表也行，存成元组才不可修改
        object.__setattr__(self, "objects", tuple(self.objects))
        check_sample_id(self.id)
        if self.status not in STATUSES:
            raise ValueError(f"样本 {self.id} 的状态“{self.status}”不在 {STATUSES} 之内")
        if self.status != "labeled" and self.objects:
            raise ValueError(f"样本 {self.id} 的状态是 {self.status}，不应该有目标")

    def to_dict(self) -> dict[str, Any]:
        """写进样本清单的一行。"""
        return {
            "id": self.id,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "objects": [o.to_dict() for o in self.objects],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sample:
        """从样本清单的一行创建。"""
        return cls(
            id=data["id"],
            width=int(data["width"]),
            height=int(data["height"]),
            status=data["status"],
            objects=tuple(Obj.from_dict(o) for o in data.get("objects", [])),
        )


def check_sample_id(sample_id: str) -> str:
    """检查样本身份的写法：相对路径、正斜杠、不能有 .. 或空段。合法时原样返回。

    Raises:
        ValueError: 写法不对。样本身份由读取器生成，写错说明读取器有缺陷。
    """
    parts = sample_id.split("/") if isinstance(sample_id, str) else [""]
    if "\\" in sample_id or sample_id.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"样本身份“{sample_id}”写法不对：应为正斜杠分隔的相对路径")
    return sample_id


@dataclass(frozen=True)
class SourceData:
    """读取器的结果：统一表示的样本，以及图片所在的目录。

    写出、导出时要把图片放进新的目录，所以除了样本，还得知道原始图片在哪：样本 s 的图片是 images / s.id。

    Attributes:
        images: 图片目录。
        samples: 样本，按样本身份排序。
        files: 图片不在 images / s.id 的位置时，样本身份 → 图片的实际位置，转换服务据此把图片整理进
            一个目录；图片已经在位时为 None。
    """

    images: Path
    samples: list[Sample]
    files: dict[str, Path] | None = None


@dataclass(frozen=True)
class Split:
    """划分结果：每个样本属于哪一份（ADR 0015）。

    划分是数据处理的一步，结果落盘，训练和评估只读它，绝不临时划分。它属于 core，
    因为划分方法要产出它，导出训练格式和数据集版本要读它。

    Attributes:
        method: 划分方法的名字，例如 "hash"。
        params: 划分方法实际使用的参数（含默认值）。
        assignment: 样本身份 → "train" / "val" / "test"。

    Raises:
        ValueError: 有样本被分到三份之外（划分方法的缺陷）。
    """

    method: str
    params: dict[str, Any]
    assignment: dict[str, str]

    def __post_init__(self) -> None:
        bad = sorted({p for p in self.assignment.values() if p not in PARTS})
        if bad:
            raise ValueError(f"划分里出现了不认识的份：{bad}，只能是 {PARTS}")

    def ids(self, part: str) -> list[str]:
        """某一份里的样本身份，按身份排序。"""
        return sorted(i for i, p in self.assignment.items() if p == part)

    def to_dict(self) -> dict[str, Any]:
        """写进 split.json 的形式：assignment 按样本身份排序，同样的划分写出同样的文件。"""
        return {
            "method": self.method,
            "params": self.params,
            "assignment": {i: self.assignment[i] for i in sorted(self.assignment)},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Split:
        """从 split.json 的内容创建。"""
        return cls(data["method"], dict(data["params"]), dict(data["assignment"]))

"""仅定义业务数据边界。坐标为原始转播帧像素，时间取视频 PTS 换算的毫秒。"""

from dataclasses import dataclass
from typing import Protocol

type Point = tuple[float, float]
type Polygon = tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class BoardFrame:
    match_id: str
    video_id: str
    pts_ms: int
    width: int
    height: int
    boards: tuple[Polygon, ...]


@dataclass(frozen=True, slots=True)
class BrandCandidate:
    board_index: int
    corners: tuple[Point, Point, Point, Point]
    brand_id: str | None
    score: float


class BrandStage(Protocol):
    """输入帧与其广告栏区域，未知品牌保留 None。"""

    def __call__(self, image: object, frame: BoardFrame) -> tuple[BrandCandidate, ...]: ...


@dataclass(frozen=True, slots=True)
class Exposure:
    """同一播出版本内的左闭右开时间区间。"""

    video_id: str
    brand_id: str
    start_ms: int
    end_ms: int
    evidence_ref: str
    rule_version: str

    def __post_init__(self) -> None:
        if not 0 <= self.start_ms < self.end_ms:
            raise ValueError("曝光区间必须非负且结束时间晚于开始时间")

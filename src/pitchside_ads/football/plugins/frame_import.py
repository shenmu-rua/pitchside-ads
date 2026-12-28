"""将本地授权比赛视频导入为待标注图片，保留采样和质检证据。"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_bytes, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.naming import check_name
from pitchside_ads.common.paths import get_workspace, raw_source_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.frame_quality import (
    SimilarFrames,
    Thresholds,
    measure,
    pixel_difference,
    signature,
)
from pitchside_ads.data.core.origin import source_part
from pitchside_ads.football.media import open_media
from pitchside_ads.football.registry import STAGES


@dataclass(slots=True)
class _Adjacent:
    previous: bytes | None = None
    pairs: int = 0
    similar: int = 0

    def add(self, thumb: bytes) -> None:
        if self.previous is not None:
            self.pairs += 1
            self.similar += pixel_difference(thumb, self.previous) <= 3.0
        self.previous = thumb

    def report(self) -> dict[str, Any]:
        return {
            "pairs": self.pairs,
            "similar": self.similar,
            "ratio": self.similar / self.pairs if self.pairs else None,
        }


def _target(source: Path, dataset: str, match: str) -> Path:
    check_name(dataset, "数据集")
    check_name(match, "比赛")
    if not isinstance(source, Path) or source.as_posix().startswith("//"):
        raise ConfigError("抽帧只接受本地独立影片")
    source = source.resolve()
    if source.as_posix().startswith("//") or not source.is_file():
        raise ConfigError("找不到本地影片")
    if (
        any(source_part(f"{folder}/frame.png") in ("val", "test") for folder in source.parts[:-1])
        or source_part(f"{dataset}/{match}/frame.png")
        or match
        in {
            "images",
            "image",
            "imgs",
            "img",
            "jpegimages",
            "labels",
            "label",
            "annotations",
            "annotation",
            "anns",
            "xmls",
            "xml",
        }
    ):
        raise ConfigError("只允许独立开发比赛，不得使用保留分区或角色目录名")
    target = raw_source_dir(f"{dataset}/{match}")
    expected = get_workspace().resolve() / "data" / "raw" / dataset / match
    if target.resolve() != expected or target.exists() or target.is_symlink():
        raise ConfigError("输出比赛目录已存在或越过 data/raw，拒绝覆盖")
    return target


@STAGES.register(
    "frame-import",
    description="本地开发比赛抽帧，筛除亮度异常、低清晰度与近似重复画面",
    requires=("cv2", "numpy"),
    extra="infer",
)
class FrameImport:
    """先暂存图片，结束后整批发布。任何写入、解码失败或取消均不发布半场。"""

    def __init__(
        self,
        *,
        sample_fps: float = 5.0,
        max_duration_ms: int = 0,
        max_candidates: int = 50000,
        min_sharpness: float = 20.0,
        min_brightness: float = 25.0,
        max_brightness: float = 235.0,
        max_hamming: int = 6,
        max_color_mae: float = 9.0,
    ) -> None:
        if not 1 <= max_candidates <= 500000:
            raise ConfigError("候选帧上限须为 1 到 500000")
        self.media = STAGES.check_params(
            "media-sampler",
            {"sample_fps": sample_fps, "max_duration_ms": max_duration_ms},
            where="frame-import",
        )
        STAGES.get("media-sampler")(**self.media)
        self.limits = Thresholds(min_sharpness, min_brightness, max_brightness)
        self.max_candidates = max_candidates
        self.similarity = {"max_hamming": max_hamming, "max_color_mae": max_color_mae}
        SimilarFrames(**self.similarity)

    def __call__(
        self, source: Path, dataset: str, match: str, *, stop: Event | None = None
    ) -> dict[str, Any]:
        """输出到 data/raw/<dataset>/<match>，证据写入运行目录。图片不自动生成标注。"""
        target = _target(source, dataset, match)
        source = source.resolve()
        config = {
            "schema": 1,
            "match": match,
            "media": self.media,
            "limits": asdict(self.limits),
            "similarity": self.similarity,
            "max_candidates": self.max_candidates,
            "audit_adjacent_gray_mae": 3.0,
        }
        with start_run("frame-import", dataset=dataset, config=config) as run:
            digest = hash_file(source)
            run.add_input("source", "sha256:" + digest)
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".frames-", dir=target.parent) as tmp:
                staging = Path(tmp) / "images"
                staging.mkdir()
                rows, report = self._collect(source, match, staging, stop)
                write_jsonl(run.path("frames.jsonl"), rows)
                run.summary.update(report)
                evidence = {
                    "source_sha256": digest,
                    "parameters": config,
                    "frames": fingerprint_of(rows),
                    "summary": report,
                }
                write_json(run.path("import.json"), evidence)
                if not report["kept"]:
                    raise ConfigError("没有可保留的帧，已保存逐帧拒绝原因")
                if report["media"]["stop_reason"] not in ("eof", "duration_limit") or (
                    stop is not None and stop.is_set()
                ):
                    raise ConfigError("采样被中止，没有发布图片")
                if report["media"]["declared_mismatch"] or hash_file(source) != digest:
                    raise ConfigError("视频帧数不完整或源内容变化，没有发布图片")
                if target.exists() or target.is_symlink():
                    raise ConfigError("比赛输出已存在，拒绝覆盖")
                staging.rename(target)
                return {
                    **report,
                    "run": run.ref,
                    "folder": target.relative_to(get_workspace()).as_posix(),
                }

    def _collect(
        self, source: Path, match: str, staging: Path, stop: Event | None
    ) -> tuple[list[dict], dict]:
        index = SimilarFrames(**self.similarity)
        before, after = _Adjacent(), _Adjacent()
        counts = Counter()
        rows = []
        with open_media(source, stop=stop, **self.media) as reader:
            for item in reader:
                if len(rows) >= self.max_candidates:
                    raise ConfigError("候选帧超过上限，请限制时长或调整采样率")
                q = measure(item.image)
                flags = self.limits.flags(q)
                row = {
                    "frame_index": item.frame_index,
                    "start_ms": item.start_ms,
                    "end_ms": item.end_ms,
                    "end_estimated": item.end_estimated,
                    "source_ms": item.source_ms,
                    "cut_id": item.cut_id,
                    "gap_before_ms": item.gap_before_ms,
                    **asdict(q),
                    "reasons": list(flags),
                }
                rows.append(row)
                if flags:
                    counts.update(flags)
                    continue
                thumb = item.image.resize((16, 9), Image.Resampling.BOX).convert("L").tobytes()
                before.add(thumb)
                sig = signature(item.image)
                near = next(index.find(sig), None)
                if near:
                    name, distance, mae = near
                    row.update(reasons=["near"], near=name, hamming=distance, color_mae=mae)
                    counts["near"] += 1
                    continue
                name = f"f{item.frame_index:09d}-{item.start_ms:012d}.png"
                path = staging / name
                buf = BytesIO()
                item.image.save(buf, format="PNG")
                atomic_write_bytes(path, buf.getvalue())
                identity = f"{match}/{name}"
                index.add(identity, sig)
                after.add(thumb)
                row.update(sample=identity, sha256=hash_file(path))
        summary = {
            "candidates": len(rows),
            "kept": len(index.signatures),
            "reasons": dict(counts),
            "before": before.report(),
            "after": after.report(),
            "media": asdict(reader.stats),
        }
        return rows, summary

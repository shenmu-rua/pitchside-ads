"""组装足球分析各阶段，处理一次播出或一张图片，不加载模型或访问服务端。"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Protocol

from PIL import Image, ImageDraw

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import atomic_write_bytes, read_json
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.exposure import Candidate, Observation, Rate, Rules
from pitchside_ads.football.media import MediaReader, MediaSample, MediaStats, _Stream, open_media
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.tracks import TrackCandidate

if TYPE_CHECKING:
    import numpy as np

    from pitchside_ads.football.inference import CalibratedPredictor
    from pitchside_ads.football.plugins.board_visibility import BoardVisibility
    from pitchside_ads.football.plugins.brand_dino import BrandDino


class VoteReview(Protocol):
    """调用方固定来源并持有补检模型。主掩膜通过可见性门槛后才执行。"""

    def predict(
        self, image: Image.Image, primary_raw_mask: np.ndarray, visibility: BoardVisibility
    ) -> np.ndarray: ...

    def evidence(self) -> dict: ...


class AnalysisCancelled(PitchsideError):
    """停止后不发布帧和报告。"""


@dataclass(frozen=True, slots=True, kw_only=True)
class AnalysisConfig:
    media: dict = field(default_factory=dict)
    board_logos: dict = field(default_factory=dict)
    board_visibility: dict | None = None
    quality: dict = field(default_factory=dict)
    tracks: dict = field(default_factory=dict)
    max_evidence_bytes: int = 512 * 1024 * 1024
    calibrated: bool = False
    temporal: dict | None = None
    ocr: dict | None = None
    cross_gallery: dict | None = None

    def __post_init__(self):
        if self.cross_gallery is not None and (
            not isinstance(self.cross_gallery, dict)
            or self.ocr is not None
            or self.temporal is not None
        ):
            raise ConfigError("跨场文字配置须为独立字典且不能与原提示链叠加")
        if self.ocr is not None and not isinstance(self.ocr, dict):
            raise ConfigError("OCR 参数须为字典")
        if self.temporal is not None and not isinstance(self.temporal, dict):
            raise ConfigError("跨帧提示参数须为字典")
        if self.board_visibility is not None and not isinstance(self.board_visibility, dict):
            raise ConfigError("栏面过滤参数须为字典")
        if not all(
            isinstance(v, dict) for v in (self.media, self.board_logos, self.quality, self.tracks)
        ):
            raise ConfigError("分析阶段参数须为字典")
        if type(self.max_evidence_bytes) is not int or self.max_evidence_bytes < 0:
            raise ConfigError("证据预算须为非负整数字节数")
        if type(self.calibrated) is not bool:
            raise ConfigError("校准状态须为布尔值")


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    frames: list[dict]
    observations: list[dict]
    summary: dict
    report: dict


def _stage(name, params):
    return STAGES.get(name)(**STAGES.check_params(name, params, where="football.analysis"))


def load_cross_gallery(path: str) -> dict:
    from pitchside_ads.football.brand_gallery import local_file, local_path

    params = read_json(local_file(local_path(path)))
    if not isinstance(params, dict):
        raise ConfigError("跨场配置须为字典")
    _stage("cross-gallery", params)
    return params


def load_ocr(path: str) -> dict:
    from pitchside_ads.football.brand_gallery import local_file, local_path

    params = read_json(local_file(local_path(path)))
    if not isinstance(params, dict):
        raise ConfigError("OCR 配置须为字典")
    _stage("adaptive-ocr", params)
    return params


def load_temporal(path: str) -> dict:
    from pitchside_ads.football.brand_gallery import local_file, local_path

    params = read_json(local_file(local_path(path)))
    if not isinstance(params, dict):
        raise ConfigError("跨帧提示配置须为字典")
    _stage("temporal-hints", params)
    return params


def load_scoreboard(layout: str) -> dict:
    """读取并验证本机转播布局，任务保存参数而不持有配置路径。"""
    from pitchside_ads.football.brand_gallery import local_file, local_path

    params = read_json(local_file(local_path(layout)))
    if not isinstance(params, dict):
        raise ConfigError("比分条配置须为字典")
    _stage("scoreboard", params)
    return params


def _check_stop(stop):
    if stop is not None and stop.is_set():
        raise AnalysisCancelled("足球分析已停止")


def _reader(source, reader, config, stop):
    if (source is None) == (reader is None):
        raise ConfigError("请在 source 和 reader 中恰选一个")
    if reader is not None:
        if not isinstance(reader, MediaReader) or reader.stats.kind not in ("file", "stream"):
            raise ConfigError("reader 需要已打开的录像或直播 MediaReader")
        if config.media:
            raise ConfigError("已打开的 reader 不能再指定采样参数")
        return nullcontext(reader)
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
        stats = MediaStats(
            "image",
            "none",
            False,
            0.0,
            width=image.width,
            height=image.height,
            decoded_frames=1,
            sampled_frames=1,
            stop_reason="image",
        )
        return nullcontext(
            MediaReader(stats, iter([MediaSample(image, 0, 0, 0, 0, False, 0, None)]))
        )
    return open_media(source, stop=stop, **config.media)


def _check_sample(sample, frames, image):
    if (
        not isinstance(sample, MediaSample)
        or not isinstance(sample.image, Image.Image)
        or min(sample.image.size) < 1
        or sample.image.mode != "RGB"
    ):
        raise ConfigError("请提供带非空 RGB 原帧的媒体采样")
    numbers = (sample.frame_index, sample.start_ms, sample.end_ms, sample.gap_before_ms)
    if sample.source_ms is not None:
        numbers += (sample.source_ms,)
    if (
        any(type(n) is not int or n < 0 for n in numbers)
        or sample.frame_index >= 10**20
        or type(sample.end_estimated) is not bool
        or not (
            (type(sample.cut_id) is int and sample.cut_id >= 0)
            or (isinstance(sample.cut_id, str) and sample.cut_id.strip())
        )
    ):
        raise ConfigError("采样帧编号、时间或镜头无效")
    if (not image and sample.start_ms >= sample.end_ms) or (
        frames
        and (
            frames[-1]["frame_index"] >= sample.frame_index
            or frames[-1]["end_ms"] > sample.start_ms
        )
    ):
        raise ConfigError("采样帧编号或时间倒退、重复或重叠")


def _encoded(image, kind):
    buffer = BytesIO()
    if kind == "mask":
        image.save(buffer, format="PNG")
    else:
        image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def _overlay(image, binary, logos):
    tint = Image.blend(image, Image.new("RGB", image.size, (0, 206, 182)), 0.4)
    preview = Image.composite(tint, image, binary)
    draw = ImageDraw.Draw(preview)
    for item in logos:
        if not item["reasons"]:
            color = "#99ff73" if item["brand_id"] is not None else "#ffbd3e"
            draw.polygon(item["quad"], outline=color, width=max(1, image.width // 480))
    return preview


@dataclass(slots=True)
class _Evidence:
    target: Path
    budget: int
    used: int = 0
    missing: int = 0

    def save(self, row, image, mask):
        # 三张一起判定，预算耗尽后跳过后续编码，继续统计全部帧。
        for name in ("original", "overlay", "mask"):
            row[name] = row[name + "_sha256"] = None
        if self.missing or self.used >= self.budget:
            self.missing += 1
            return
        binary = Image.fromarray(mask.astype("uint8") * 255)
        preview = _overlay(image, binary, row["logos"])
        files = {
            "original": _encoded(image, "original"),
            "overlay": _encoded(preview, "overlay"),
            "mask": _encoded(binary, "mask"),
        }
        size = sum(map(len, files.values()))
        if self.used + size > self.budget:
            self.missing += 1
            return
        for key, payload in files.items():
            suffix = "png" if key == "mask" else "jpg"
            path = Path(f"{row['frame_index']:09d}") / f"{key}.{suffix}"
            atomic_write_bytes(self.target / path, payload)
            row[key] = "frames/" + path.as_posix()
            row[key + "_sha256"] = hashlib.sha256(payload).hexdigest()
        self.used += size


def _matches(crops, gallery, descriptors=None):
    if not crops:
        return []
    if gallery is None:
        return [None] * len(crops)
    matches = (
        gallery.match(crops)
        if descriptors is None
        else gallery.match(crops, descriptors=descriptors)
    )
    if len(matches) != len(crops):
        raise ConfigError("品牌匹配数量与裁正标志不一致")
    for match in matches:
        if (
            (match.reason == "matched") != (match.brand_id is not None)
            or (match.brand_id is not None and match.score is None)
            or (
                match.score is not None
                and (type(match.score) not in (float, int) or not -1 <= match.score <= 1)
            )
        ):
            raise ConfigError("品牌匹配状态或相似度无效")
    return matches


def _candidate_details(logo, index, ref):
    return {
        "id": f"{ref}:logo:{index}",
        "tile_index": logo.tile_index,
        "quad": list(logo.quad),
        "score": logo.score,
        "coverage": logo.coverage,
        "reasons": list(logo.reasons),
        "duplicate_of": logo.duplicate_of,
        "match": None,
        "brand_id": None,
        "quality": None,
    }


def _brand_status(matches):
    if not matches:
        return "no_logo"
    if all(m is None or m.reason == "no_gallery" for m in matches):
        return "no_gallery"
    count = sum(m.brand_id is not None for m in matches)
    if not count:
        return "unknown"
    return "recognized" if count == len(matches) else "mixed"


def _supplement(primary, expanded, row):
    """在原始候选和切片之后追加。拒绝框不参加去重，也不进入新增清单。"""
    from pitchside_ads.eval.board_vote import supplemental_candidates

    def entries(items):
        return [dict(quad=item.quad, score=item.score) for item in items if item.patch is not None]

    additions = supplemental_candidates(entries(primary.candidates), entries(expanded.candidates))
    # 同分同坐标时保留稳定排序中的第一项及其切片来源。
    by_key = {}
    for item in expanded.candidates:
        if item.patch is not None:
            by_key.setdefault((item.quad, item.score), item)
    extra = []
    for entry in additions:
        item = by_key[(entry["quad"], entry["score"])]
        extra.append(
            replace(
                item, tile_index=item.tile_index + len(primary.tiles), review_reason="board_vote"
            )
        )
    row["vote_review"].update(
        primary_tiles=len(primary.tiles),
        primary_logos=len(primary.candidates),
        added=len(extra),
        skipped_tiles=expanded.skipped_tiles,
        ignored_components=expanded.ignored_components,
    )
    return replace(
        primary,
        tiles=primary.tiles + expanded.tiles,
        candidates=primary.candidates + tuple(extra),
        skipped_tiles=primary.skipped_tiles + expanded.skipped_tiles,
        ignored_components=primary.ignored_components + expanded.ignored_components,
    ), extra


class _Pipeline:
    def __init__(self, board, logo, gallery, rules, config, stop, vote_review=None):
        if getattr(board, "task", None) != "segment" or (
            logo is not None and getattr(logo, "task", None) != "obb"
        ):
            raise ConfigError("栏面和标志模型须分别支持 segment 和 obb")
        self.board, self.logo, self.rules, self.stop = board, logo, rules, stop
        self.brand_info = gallery.evidence() if gallery is not None else {}
        self.gallery = None if self.brand_info.get("references") == 0 else gallery
        self.visibility = (
            _stage("board-visibility", config.board_visibility)
            if config.board_visibility is not None
            else None
        )
        self.previous_mark = None
        self.locate = _stage("board-logos", config.board_logos)
        self.local_marks = config.board_logos.get("match_marks", False)
        if self.local_marks:
            if gallery is not None or vote_review is not None or logo is None:
                raise ConfigError("本场模板识别须独立使用标志模型")
            self.brand_info = {
                "method": "commercial-template-v1",
                "gallery_sha256": config.board_logos["marks_sha256"],
                "calibrated": False,
            }
        self.vote_review = vote_review
        if vote_review is not None:
            if (
                self.logo is None
                or self.gallery is None
                or self.visibility is None
                or type(self.brand_info.get("references")) is not int
                or self.brand_info["references"] <= 0
            ):
                raise ConfigError("栏面补检需要标志模型、非空品牌图库和栏面过滤")
            self.vote_info = deepcopy(vote_review.evidence())
            if not isinstance(self.vote_info, dict) or not self.vote_info:
                raise ConfigError("缺少栏面补检来源")
        self.cross_gallery = None
        self.ocr = None
        self.ocr_stats = {}
        self.raw_brands = {}
        if config.ocr is not None:
            if not self.brand_info.get("suggestion") or self.gallery is None or self.logo is None:
                raise ConfigError("文字提示需要启用拒识的图库和标志模型")
            self.ocr = _stage("adaptive-ocr", config.ocr)
        self.temporal = None
        if config.temporal is not None:
            if not self.brand_info.get("suggestion") or self.gallery is None or self.logo is None:
                raise ConfigError("跨帧提示需要已启用拒识的图库和标志模型")
            self.temporal = _stage("temporal-hints", config.temporal)
        self.measure = _stage("visibility-quality", config.quality)
        self.track = _stage("brand-tracks", config.tracks)

    def _logos(self, image, mask, row, descriptors):
        if self.vote_review is not None:
            row["vote_review"] = dict(
                primary_tiles=0, primary_logos=0, added=0, skipped_tiles=0, ignored_components=0
            )
        if not row["board_pixels"]:
            row.update(logo_status="no_board", brand_status="no_board")
            return [], []
        if self.logo is None:
            row.update(logo_status="no_model", brand_status="no_logo_model")
            return [], []
        rect = row.get("masked_scoreboard")
        layout = {"excluded_rect": tuple(rect)} if rect else {}
        result = self.locate(image, mask, self.logo, **layout)
        _check_stop(self.stop)
        valid = [v for v in result.candidates if v.patch is not None]
        matches = (
            [self.locate.match_template(v) for v in valid]
            if self.local_marks
            else _matches([v.patch for v in valid], self.gallery, descriptors)
        )
        matches = [
            replace(m, brand_id=None, reason="edge_review") if v.review_reason and m else m
            for v, m in zip(valid, matches, strict=True)
        ]
        _check_stop(self.stop)
        if self.vote_review is not None:
            import numpy as np

            expanded_mask = self.vote_review.predict(image, mask.copy(), self.visibility)
            _check_stop(self.stop)
            if (
                not isinstance(expanded_mask, np.ndarray)
                or expanded_mask.dtype != bool
                or expanded_mask.shape != mask.shape
            ):
                raise ConfigError("栏面补检须返回与主掩膜同尺寸的二维 bool 掩膜")
            if rect:
                x, y, right, bottom = rect
                expanded_mask = expanded_mask.copy()
                expanded_mask[y:bottom, x:right] = False
            expanded = self.locate(image, expanded_mask, self.logo, supplemental=True, **layout)
            _check_stop(self.stop)
            result, extra = _supplement(result, expanded, row)
            # 单独检索，保证补检框不改变原有批次、得分或品牌归属。
            suggestions = _matches([v.patch for v in extra], self.gallery, descriptors)
            if any(m.score is None or m.reason == "no_gallery" for m in suggestions):
                raise ConfigError("栏面补检缺少图库检索证据")
            matches.extend(replace(m, brand_id=None, reason="vote_review") for m in suggestions)
            _check_stop(self.stop)
        if not result.tiles:
            status = "no_tiles"
        elif not result.candidates:
            status = "no_logo"
        else:
            status = "detected" if matches else "rejected"
        row.update(
            logo_status=status,
            brand_status=_brand_status(matches),
            tiles=[list(tile) for tile in result.tiles],
            ignored_components=result.ignored_components,
            skipped_tiles=result.skipped_tiles,
        )
        brands = {m.brand_id for m in matches if m is not None and m.brand_id is not None}
        candidates, tracks = [], []
        ref = f"frame:{row['frame_index']}"
        for i, item in enumerate(result.candidates):
            details = _candidate_details(item, i, ref)
            if item.review_reason:
                details["review_reason"] = item.review_reason
            if getattr(item, "template_hint", None):
                details["template_hint"] = item.template_hint
            if getattr(item, "template_anchor", None) is not None:
                details["template_anchor"] = f"{ref}:logo:{item.template_anchor}"
            row["logos"].append(details)
            if item.patch is None:
                continue
            match = matches[len(candidates)]
            brand = match.brand_id if match is not None else None
            score = match.score if match is not None else None
            quality = self.measure(
                image, mask, item.quad, rules=self.rules, other_brands=len(brands - {brand})
            )
            if item.review_reason == "board_vote":
                # 原片证据、分区核查和计费质量均使用主掩膜，另存补检覆盖。
                details.update(vote_coverage=item.coverage, coverage=quality.coverage)
            details.update(
                match=match.to_dict() if match is not None else None,
                brand_id=brand,
                quality=asdict(quality),
            )
            if self.cross_gallery and match is not None:
                self.cross_gallery(item.patch, details["match"])
                _check_stop(self.stop)
            # 规则要求归一化品牌分数。保留原始余弦，不用 OBB 置信度替代品牌分数。
            candidates.append(
                Candidate(
                    details["id"],
                    brand,
                    max(0.0, score or 0.0),
                    quality.area_ratio,
                    quality.position,
                    quality.clarity,
                    ref,
                )
            )
            tracks.append(TrackCandidate(details["id"], brand, item.quad, quality.quality))
        return candidates, tracks

    def process(self, sample, evidence, image_only):
        import numpy as np

        image = sample.image
        scoreboard = self.locate.scoreboard
        rect = scoreboard(image) if scoreboard and scoreboard.before_inference else None
        if rect:
            image = image.copy()
            image.paste((128, 128, 128), rect)
        mask = self.board.predict(image, image.size)
        _check_stop(self.stop)
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != bool
            or mask.shape != (image.height, image.width)
        ):
            raise ConfigError("栏面预测须为与原帧同尺寸的二维 bool 并集掩膜")
        if rect:
            x, y, right, bottom = rect
            mask = mask.copy()
            mask[y:bottom, x:right] = False
        raw_pixels = pixels = int(mask.sum())
        if self.visibility is not None and pixels and not self.visibility(pixels, mask.size):
            mask = np.zeros_like(mask)
            pixels = 0
        row = {
            "frame_index": sample.frame_index,
            "start_ms": sample.start_ms,
            "end_ms": sample.end_ms,
            "cut_id": sample.cut_id,
            "source_ms": sample.source_ms,
            "gap_before_ms": sample.gap_before_ms,
            "end_estimated": sample.end_estimated,
            "width": image.width,
            "height": image.height,
            "board_pixels": pixels,
            "area_ratio": pixels / (image.width * image.height),
            "board_visible": pixels > 0,
            "logos": [],
            "tracks": [],
            "tiles": [],
            "ignored_components": 0,
            "skipped_tiles": 0,
        }
        if self.visibility is not None:
            row["board_visibility"] = {
                "raw_pixels": raw_pixels,
                "min_area_ratio": self.visibility.min_area_ratio,
                "filtered": pixels != raw_pixels,
            }
        if rect:
            row["masked_scoreboard"] = list(rect)
        descriptors = [] if self.temporal or self.ocr else None
        if self.locate.marks is not None:
            if (
                not pixels
                or self.previous_mark != (sample.cut_id, sample.start_ms)
                or sample.gap_before_ms
            ):
                self.locate.support.clear()
            self.previous_mark = (sample.cut_id, sample.end_ms)
        candidates, tracks = self._logos(image, mask, row, descriptors)
        if self.ocr:
            matched = (item for item in row["logos"] if item.get("match"))
            for item, desc in zip(matched, descriptors, strict=True):
                if item["match"].get("withheld"):
                    self.raw_brands[item["id"]] = desc[0]
        if self.temporal:
            self.temporal(row, descriptors)
        observation = None
        if not image_only:
            start, end, cut = sample.start_ms, sample.end_ms, str(sample.cut_id)
            observation = Observation(start, end, cut, pixels > 0, tuple(candidates))
            for point in self.track(start, end, cut, tracks):
                row["tracks"].append(
                    {
                        **asdict(point),
                        "quad": list(point.quad),
                        "candidate_ids": list(point.candidate_ids),
                    }
                )
        evidence.save(row, sample.image, mask)
        return row, observation


def _summary(frames, stats, config, source_sha256, model, evidence, report):
    media = asdict(stats)
    image = stats.kind == "image"
    gaps, gap_ms, unsearched, unknown = 0, 0, 0, 0
    previous_end = stats.first_ms
    for frame in frames:
        gap = max(
            frame["gap_before_ms"],
            frame["start_ms"] - previous_end if previous_end is not None else 0,
        )
        if gap:
            gaps += 1
            gap_ms += gap
        previous_end = frame["end_ms"]
        duration = frame["end_ms"] - frame["start_ms"]
        if frame["brand_status"] in ("no_logo_model", "no_gallery"):
            unsearched += duration
        elif frame["brand_status"] in ("unknown", "mixed"):
            unknown += duration
    gaps, gap_ms = max(gaps, stats.gaps), max(gap_ms, stats.gap_ms)
    limits = []
    if image:
        limits.append("单张图片只提供定位与匹配，不计时、不计价。")
    if stats.stop_reason == "duration_limit" or stats.duration_limited:
        limits.append("已按时长上限停止，仅覆盖指定片段。")
    if stats.stop_reason == "frame_limit":
        limits.append("已达到帧数或记录容量上限，仅统计已分析片段。")
    if stats.stop_reason == "operator_stop":
        limits.append("已手动结束直播，仅统计结束前已采样的有效片段。")
    if stats.stop_reason == "disconnected" or stats.disconnects:
        limits.append("直播有断流，未观察的时间不参与统计。")
    if stats.declared_mismatch:
        limits.append("解码帧数与文件声明不符，播出可能不完整。")
    if stats.clock_estimated:
        limits.append("使用到达时钟估算时间，不能替代完整播出时间戳。")
    if gaps or gap_ms or stats.dropped_tails:
        limits.append("时间轴有间断或无法确认的尾帧，未补记曝光。")
    coverage = not limits and stats.kind == "file" and stats.stop_reason == "eof"
    if stats.kind == "stream":
        limits.append("直播只覆盖已接收片段，无法确认完整播出。")
    if source_sha256 is None:
        limits.append("缺少源文件摘要，不能完整复核来源。")
    if evidence.missing:
        limits.append(f"图片证据预算不足，{evidence.missing} 帧只保存分析数据。")
    if model.visibility is not None:
        filtered = sum(f["board_visibility"]["filtered"] for f in frames)
        limits.append(
            f"已按栏面最低占比 {model.visibility.min_area_ratio:.4%} 过滤 {filtered} 个采样，"
            "远景小栏面可能漏计。"
        )
    if model.logo is None:
        limits.append("未加载标志模型，栏面没有候选不能证明没有标志。")
    if config.board_logos.get("scoreboard"):
        limits.append("已按指定转播布局过滤比分条内标志。更换布局需重新核对。")
        if config.board_logos["scoreboard"].get("before_inference"):
            count = sum("masked_scoreboard" in frame for frame in frames)
            limits.append(f"推理前已遮挡 {count} 帧比分条，原始证据未遮挡。")
    if model.cross_gallery:
        count = sum("text_hint" in (logo.get("match") or {}) for f in frames for logo in f["logos"])
        if model.cross_gallery.graphics:
            hints = [
                match["graphic_hint"]
                for f in frames
                for logo in f["logos"]
                if "graphic_hint" in (match := logo.get("match") or {})
            ]
            shapes = sum(h["source_id"].startswith("shape:") for h in hints)
            limits.append(
                f"文字参考补充 {len(hints) - shapes} 条图形提示，几何模板补充 {shapes} 条，均未确认、不计时。"
            )
        limits.append(
            f"跨场文字模式保留 {count} 条独立文字提示。图形和模糊标志可能漏识，复核前不计时。"
        )
    if model.ocr:
        extra = model.ocr_stats["additional"]
        hints = model.ocr_stats["hints"]
        limits.append(f"OCR 追加 {extra} 次邻帧裁剪识别，补充 {hints} 条文字提示，不计时。")
    if config.temporal:
        count = sum("temporal" in (logo["match"] or {}) for f in frames for logo in f["logos"])
        limits.append(f"跨帧补充 {count} 条待复核提示，未自动确认品牌或补时。")
    if model.brand_info.get("suggestion"):
        withheld = sum(
            bool((logo["match"] or {}).get("withheld")) for f in frames for logo in f["logos"]
        )
        limits.append(f"已对 {withheld} 个证据不足的候选隐藏图库近邻，保留未知供复核。")
    if model.vote_review is not None:
        added = sum(f["vote_review"]["added"] for f in frames)
        limits.append(f"栏面补检追加 {added} 个候选，复核前不计入品牌曝光，质量按主掩膜核算。")
    if model.local_marks:
        limits.append(
            "本场图库与旋转框联合识别，分数为模板相关系数。未运行额外栏面投票，结果仅供复核试算。"
        )
    elif model.gallery is None:
        limits.append("无品牌图库，未执行品牌检索。")
    if any(f["skipped_tiles"] for f in frames):
        limits.append("部分栏面超过切片上限，未检查全部区域。")
    if any(f["ignored_components"] for f in frames):
        limits.append("低于尺寸或面积门槛的栏面区域未执行标志定位。")
    info = model.brand_info
    calibrated = bool(
        config.calibrated
        and model.visibility is None
        and model.logo is not None
        and model.gallery is not None
        and info.get("brands", 0) >= 2
        and info.get("threshold") is not None
        and info.get("margin") is not None
    )
    if not calibrated:
        limits.append("分析未完整校准，质量与估值仅供试算。")
    stages = {
        "media": "image" if image else "media-sampler",
        "board": "segment",
        "logo": "board-logos" if model.logo is not None else "no_model",
        "brand": "no_logo_model"
        if model.logo is None
        else ("brand-dino" if model.gallery is not None else "no_gallery"),
        "quality": "visibility-quality" if model.logo is not None else "not_run",
        "tracks": "not_run" if image else "brand-tracks",
        "exposure": "not_applicable" if image else "exposure",
    }
    if model.local_marks:
        stages["brand"] = "commercial-template-v1"
    if model.visibility is not None:
        stages["board_visibility"] = "board-visibility"
    return {
        "media": media,
        "source_sha256": source_sha256,
        "frames_sha256": hashlib.sha256(canonical_json(frames).encode("utf-8")).hexdigest(),
        "stages": stages,
        "limitations": limits,
        "calibrated": calibrated,
        "coverage_complete": coverage,
        "gap_ms": gap_ms,
        "gaps": gaps,
        "evidence_complete": evidence.missing == 0,
        "evidence_bytes": evidence.used,
        "max_evidence_bytes": evidence.budget,
        "missing_evidence_frames": evidence.missing,
        "observed_ms": report["observed_ms"],
        "board_visible_ms": report["board_visible_ms"],
        "board_visible_seconds": report["board_visible_ms"] / 1000,
        "board_visible_frames": sum(row["board_visible"] for row in frames),
        "estimated_end_frames": sum(row["end_estimated"] for row in frames),
        "unsearched_ms": unsearched,
        "unknown_brand_ms": unknown,
        "brand_evidence": info,
        **({"cross_gallery": deepcopy(config.cross_gallery)} if config.cross_gallery else {}),
        **({"ocr": deepcopy(config.ocr), "ocr_stats": model.ocr_stats} if model.ocr else {}),
        **({"temporal": deepcopy(config.temporal)} if config.temporal else {}),
        **(
            {"scoreboard": deepcopy(config.board_logos["scoreboard"])}
            if config.board_logos.get("scoreboard")
            else {}
        ),
        **({"vote_review": model.vote_info} if model.vote_review is not None else {}),
        **(
            {"detail_recheck": True}
            if model.vote_review is not None and config.board_logos.get("detail_recheck")
            else {}
        ),
    }


def _options(config):
    if config is None:
        return AnalysisConfig()
    if isinstance(config, AnalysisConfig):
        return config
    if isinstance(config, dict):
        try:
            return AnalysisConfig(**config)
        except TypeError:
            pass
    raise ConfigError("请提供有效的 AnalysisConfig 或同名字段字典")


def run_analysis(
    *,
    media_root: Path,
    video_id: str,
    board: CalibratedPredictor,
    rules: Rules,
    source: Path | _Stream | Image.Image | None = None,
    reader: MediaReader | None = None,
    logo: CalibratedPredictor | None = None,
    gallery: BrandDino | None = None,
    vote_review: VoteReview | None = None,
    rates: Iterable[Rate] = (),
    source_sha256: str | None = None,
    config: AnalysisConfig | dict | None = None,
    stop: Event | None = None,
    on_progress: Callable | None = None,
    ocr_video: Path | None = None,
    ocr_weights: Path | None = None,
    on_frame: Callable[[dict], bool | None] | None = None,
) -> AnalysisResult:
    """处理本地录像、受控直播或已解码图片。调用方持有模型与外部 reader。

    开启 OCR 后按需回读本地录像。文字提示只出现在最终记录。

    on_frame 收到已处理帧的独立副本。仅返回 False 表示达到记录预算，保留本帧后结束。
    启用双向复核后，回调不含后续帧贡献的提示，以最终帧记录为准。
    外部直播 reader 可用 operator_stop 标记正常结束片段。stop 仍表示取消且不发布。
    """
    _check_stop(stop)
    options = _options(config)
    if source_sha256 is not None and (
        not isinstance(source_sha256, str) or not re.fullmatch("[0-9a-f]{64}", source_sha256)
    ):
        raise ConfigError("源文件摘要须为小写 SHA-256")
    model = _Pipeline(board, logo, gallery, rules, options, stop, vote_review)
    if options.cross_gallery is not None:
        if not model.brand_info.get("suggestion") or model.gallery is None or model.logo is None:
            raise ConfigError("跨场模式仅适用于启用拒识的图库和标志模型")
        model.cross_gallery = _stage("cross-gallery", options.cross_gallery)
        model.cross_gallery.bind(
            ocr_weights, model.gallery.brand_ids, model.brand_info.get("gallery_sha256")
        )
    compute = _stage("exposure", {})
    prices = () if isinstance(source, Image.Image) else tuple(rates)
    empty = compute(video_id, [], rules, rates=prices)
    frames, observations = [], []
    elapsed = 0
    with new_output(Path(media_root) / "frames") as folder:
        evidence = _Evidence(folder, options.max_evidence_bytes)
        with _reader(source, reader, options, stop) as opened:
            stats = opened.stats
            if (options.temporal or options.cross_gallery) and stats.kind != "file":
                raise ConfigError("跨帧提示仅支持文件录像")
            image = stats.kind == "image"
            for sample in opened:
                _check_stop(stop)
                _check_sample(sample, frames, image)
                row, observation = model.process(sample, evidence, image)
                frames.append(row)
                if observation is not None:
                    observations.append(observation)
                elapsed += sample.end_ms - sample.start_ms
                _check_stop(stop)
                if on_progress is not None:
                    ratio = None
                    if stats.declared_frames and stats.declared_frames > 0:
                        ratio = min(0.999, (sample.frame_index + 1) / stats.declared_frames)
                    on_progress(
                        processed_frames=len(frames), processed_ms=elapsed, progress_ratio=ratio
                    )
                _check_stop(stop)
                if on_frame is not None and on_frame(deepcopy(row)) is False and not image:
                    if stats.stop_reason not in ("stopped", "operator_stop"):
                        stats.stop_reason = "frame_limit"
                    break
            _check_stop(stop)
            if stats.stop_reason == "operator_stop" and stats.kind != "stream":
                raise ConfigError("只有直播允许手动结束并保留结果")
            if stats.stop_reason == "stopped":
                raise AnalysisCancelled("足球分析已停止")
            if not frames or stats.stop_reason not in {
                "eof",
                "image",
                "duration_limit",
                "frame_limit",
                "operator_stop",
                "disconnected",
            }:
                raise ConfigError("没有有效采样或解码未正常结束")
            if stats.sampled_frames != len(frames):
                raise ConfigError("采样总数与分析帧数不符")
        if model.cross_gallery and model.cross_gallery.graphics:
            model.cross_gallery.graphics(frames, check=lambda: _check_stop(stop))
        if model.ocr:
            video = source if isinstance(source, Path) else ocr_video
            if stats.kind != "file" or video is None or ocr_weights is None:
                raise ConfigError("文字提示需要本地录像和 OCR 权重")
            model.ocr_stats = model.ocr(
                frames,
                model.raw_brands,
                video=video,
                weights=ocr_weights,
                check=lambda: _check_stop(stop),
            )
        report = empty if image else compute(video_id, observations, rules, rates=prices)
        summary = _summary(frames, stats, options, source_sha256, model, evidence, report)
        rows = []
        for obs in observations:
            data = asdict(obs)
            data["candidates"] = list(data["candidates"])
            rows.append(data)
        _check_stop(stop)
        return AnalysisResult(frames, rows, summary, report)

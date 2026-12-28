"""单播出离线轨迹消融。两种候选范围各自固定一次人工配对。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.track_assignment import assign, threshold, validate_candidates
from pitchside_ads.football.tracks import TrackCandidate, TrackPoint, check_span


@dataclass(frozen=True, slots=True)
class TrackFrame:
    """人工帧也使用此类型。人工 candidate_id 表示镜头内目标身份，不输入跟踪器。"""

    frame_index: int
    start_ms: int
    end_ms: int
    cut_id: int | str
    candidates: tuple[TrackCandidate, ...]

    def __post_init__(self):
        check_span(self.start_ms, self.end_ms)
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ConfigError("帧号须为非负整数")
        if not (
            (type(self.cut_id) is int and self.cut_id >= 0)
            or (isinstance(self.cut_id, str) and self.cut_id.strip())
        ):
            raise ConfigError("镜头标识须为非负整数或非空字符串")
        object.__setattr__(self, "candidates", validate_candidates(self.candidates))

    @property
    def key(self):
        return self.frame_index, self.start_ms, self.end_ms, self.cut_id


class _Evaluation:
    """按连续标注段统计。人工目标离开、切镜和断流均会结束其当前片段。"""

    def __init__(self):
        self.predictions = 0
        self.targets = []
        self.current = {}
        self.last = {}

    def observe(self, frame, shot, truth, selection, pairs, points):
        self.predictions += len(points)
        by_candidate = {p.candidate_id: p.track_id for p in points}
        hits = {p.left: p for p in pairs}
        active = {}
        detail = []
        for i, item in enumerate(truth):
            name = item.candidate_id
            row = self.current.get(name)
            if row is None or row["shot"] != shot:
                row = {
                    "shot": shot,
                    "truth_id": name,
                    "brand_id": item.brand_id,
                    "first_frame": frame.frame_index,
                    "observations": 0,
                    "tp": 0,
                    "fn": 0,
                    "id_switches": 0,
                    "fragmentations": 0,
                    "matched_segments": 0,
                    "ambiguous_matches": 0,
                }
                self.targets.append(row)
                self.last[name] = (None, False)
            active[name] = row
            row["last_frame"] = frame.frame_index
            row["observations"] += 1
            if i not in hits:
                row["fn"] += 1
                self.last[name] = (self.last[name][0], False)
                continue
            pair = hits[i]
            candidate = selection[pair.right].candidate_id
            tid = by_candidate[candidate]
            last_tid, adjacent = self.last[name]
            switch = last_tid is not None and tid != last_tid
            recovered = last_tid is not None and not adjacent
            row["tp"] += 1
            row["id_switches"] += int(switch)
            row["fragmentations"] += int(recovered)
            row["matched_segments"] += int(switch or not adjacent)
            row["ambiguous_matches"] += int(pair.ambiguous)
            self.last[name] = (tid, True)
            detail.append(
                {
                    "truth_id": name,
                    "candidate_id": candidate,
                    "track_id": tid,
                    "iou": pair.iou,
                    "ambiguous": pair.ambiguous,
                    "id_switch": switch,
                    "recovered": recovered,
                }
            )
        self.current = active
        used = {m["candidate_id"] for m in detail}
        return {
            "matches": detail,
            "missed_truth": [t.candidate_id for i, t in enumerate(truth) if i not in hits],
            "unmatched_candidates": [
                c.candidate_id for c in selection if c.candidate_id not in used
            ],
        }

    def result(self):
        total = {
            k: sum(t[k] for t in self.targets)
            for k in (
                "tp",
                "fn",
                "id_switches",
                "matched_segments",
                "fragmentations",
                "ambiguous_matches",
            )
        }
        hits = total["tp"]
        actual = hits + total["fn"]
        total.update(
            truth_count=actual,
            predicted_count=self.predictions,
            fp=self.predictions - hits,
            precision=hits / self.predictions if self.predictions else None,
            recall=hits / actual if actual else None,
        )
        return {"summary": total, "targets": self.targets}


def _build(name, **params):
    return STAGES.get(name)(**STAGES.check_params(name, params, where="离线轨迹对照"))


def _point(p: TrackPoint):
    return {
        "candidate_id": p.candidate_id,
        "track_id": p.track_id,
        "brand_id": p.brand_id,
        "association_iou": p.association_iou,
        "candidate_ids": list(p.candidate_ids),
    }


def _candidates(items):
    return [
        {
            "candidate_id": c.candidate_id,
            "brand_id": c.brand_id,
            "quad": list(c.quad),
            "quality": c.quality,
        }
        for c in items
    ]


def compare_tracks(
    video_id: str,
    frames: Iterable[TrackFrame],
    truth: Iterable[TrackFrame] | None = None,
    *,
    min_iou: float = 0.25,
    eval_iou: float = 0.5,
) -> dict:
    """每次调用重建状态，输入完整、按时间排序的观察序列。无真值时只输出关联诊断。"""
    if not isinstance(video_id, str) or not video_id.strip():
        raise ConfigError("请指定单一播出版本")
    min_iou, eval_iou = threshold(min_iou), threshold(eval_iou)
    frames = tuple(frames)
    if not frames or not all(isinstance(f, TrackFrame) for f in frames):
        raise ConfigError("须提供非空的 TrackFrame 序列")
    if truth is not None:
        truth = tuple(truth)
        if len(truth) != len(frames) or any(
            not isinstance(a, TrackFrame) or a.key != b.key
            for a, b in zip(truth, frames, strict=True)
        ):
            raise ConfigError("人工真值须与每帧的帧号、时段和镜头逐一对齐")
    trackers = {
        "brand_iou": _build("brand-tracks", min_iou=min_iou),
        "brand_motion": _build("motion-tracks", min_iou=min_iou),
        "all_iou": _build("motion-tracks", min_iou=min_iou, motion=False),
        "all_motion": _build("motion-tracks", min_iou=min_iou),
    }
    scores = {k: _Evaluation() for k in trackers}
    summary = {k: {"track_count": 0, "point_count": 0, "ambiguous_links": 0} for k in trackers}
    unique = {k: set() for k in trackers}
    records = []
    previous = None
    shot = 0
    identities = {}
    for number, frame in enumerate(frames):
        if previous and (
            frame.frame_index <= previous.frame_index or frame.start_ms < previous.end_ms
        ):
            raise ConfigError("按帧号和时间递增输入，时段不能重叠")
        if not previous or previous.end_ms != frame.start_ms or previous.cut_id != frame.cut_id:
            shot += 1
            identities.clear()
        previous = frame
        labels = truth[number].candidates if truth is not None else ()
        for label in labels:
            if (
                label.brand_id is None
                or identities.setdefault(label.candidate_id, label.brand_id) != label.brand_id
            ):
                raise ConfigError("人工目标须有明确品牌，同一镜头内标识与品牌须一致")

        args = frame.start_ms, frame.end_ms, frame.cut_id
        points = trackers["brand_iou"](*args, frame.candidates)
        representatives = {p.candidate_id for p in points}
        groups = {
            "brand": tuple(c for c in frame.candidates if c.candidate_id in representatives),
            "all": tuple(c for c in frame.candidates if c.brand_id is not None),
        }
        variants = {}
        for group, items in groups.items():
            # 两个算法的人工配对只做一次，顺序只依赖标识，与算法分配的 track_id 无关。
            pairs = assign(labels, items, eval_iou)[0] if truth is not None else []
            for mode in ("iou", "motion"):
                key = group + "_" + mode
                stage = trackers[key]
                baseline = key == "brand_iou"
                found = points if baseline else stage(*args, items)
                links = [] if baseline else list(stage.last_links)
                stats = summary[key]
                unique[key].update(p.track_id for p in found)
                stats["track_count"] = len(unique[key])
                stats["point_count"] += len(found)
                stats["ambiguous_links"] += sum(link["ambiguous"] for link in links)
                variants[key] = {
                    "points": [_point(p) for p in found],
                    "predictions": [] if baseline else list(stage.last_predictions),
                    "links": links,
                    "evaluation": scores[key].observe(frame, shot, labels, items, pairs, found)
                    if truth is not None
                    else None,
                }
        records.append(
            {
                "frame_index": frame.frame_index,
                "start_ms": frame.start_ms,
                "end_ms": frame.end_ms,
                "cut_id": frame.cut_id,
                "shot": shot,
                "candidates": _candidates(frame.candidates),
                "unknown_ids": [c.candidate_id for c in frame.candidates if c.brand_id is None],
                "truth": [
                    {"track_id": t.candidate_id, "brand_id": t.brand_id, "quad": list(t.quad)}
                    for t in labels
                ]
                if truth is not None
                else None,
                "variants": variants,
            }
        )

    metrics = {k: v.result() for k, v in scores.items()} if truth is not None else None
    delta = None
    if metrics is not None:
        delta = {
            g: {
                k: metrics[g + "_motion"]["summary"][k] - metrics[g + "_iou"]["summary"][k]
                for k in ("id_switches", "fragmentations", "matched_segments", "tp", "fp", "fn")
            }
            for g in ("brand", "all")
        }
    return {
        "schema": "football-track-comparison-v1",
        "video_id": video_id,
        "scope": "tracking_only",
        "min_iou": min_iou,
        "eval_iou": eval_iou,
        "summary": summary,
        "frames": records,
        "evaluation": metrics,
        "motion_minus_iou": delta,
    }

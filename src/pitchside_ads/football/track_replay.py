"""只读本地足球核验包，单独发布轨迹对照。重放不改报告和签认。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import NAME_RE
from pitchside_ads.football.brand_gallery import local_path
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export_verify import (
    DIGEST,
    _listed,
    _safe,
    _unique,
    digest,
    linked,
    verify_bundle,
)
from pitchside_ads.football.track_comparison import TrackFrame, compare_tracks
from pitchside_ads.football.tracks import TrackCandidate

_FIELDS = ("frame_index", "start_ms", "end_ms", "cut_id")


def _require(ok, message):
    if not ok:
        raise ConfigError(message)


def _local(path):
    _require(isinstance(path, (str, Path)), "请提供本机路径")
    try:
        path = local_path(str(path))
    except ConfigError:
        raise ConfigError("轨迹对照只读取本机普通路径") from None
    _require(not any(linked(p) for p in (*reversed(path.parents), path)), "禁止符号链接或联接")
    return path.resolve()


def _read(path, expected=None):
    _require(path.is_file() and path.stat().st_nlink == 1, "须提供独立的普通文件")
    raw = path.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    _require(expected is None or pin == expected, "本机文件与指定摘要不符")
    data = json.loads(raw, object_pairs_hook=_unique)
    _safe(data)
    return data, pin


def _inside(item, row):
    size = (row["width"], row["height"])
    _require(
        all(type(n) is int and n > 0 for n in size)
        and all(0 <= v <= size[i % 2] for i, v in enumerate(item.quad)),
        "须按原帧尺寸提供画面内的四角坐标",
    )
    return item


def _observations(facts):
    rows = facts["frames"]
    summary = facts["summary"]
    media = summary["media"]
    _require(
        media["kind"] in ("file", "stream")
        and rows
        and media.get("sampled_frames", len(rows)) == len(rows)
        and summary["stages"].get("tracks") == "brand-tracks",
        "请提供包含逐帧观察和原短轨迹的完整视频或直播核验包",
    )
    evidence = facts["report"]["evidence"]
    used = set()
    previous = None
    for row in rows:
        gap = row["gap_before_ms"]
        _require(
            type(gap) is int
            and gap >= 0
            and type(row["end_estimated"]) is bool
            and (previous is None or previous + gap <= row["start_ms"]),
            "断流或时间记录与帧区间冲突",
        )
        previous = row["end_ms"]
        valid = []
        for index, item in enumerate(row["logos"]):
            cid = f"frame:{row['frame_index']}:logo:{index}"
            brand = item["brand_id"]
            match = item["match"]
            _require(cid == item["id"] and type(item["reasons"]) is list, "候选编号或拒绝记录无效")
            if item["reasons"]:
                _require(
                    brand is None and match is None and item["quality"] is None,
                    "拒绝的四角不能有品牌或质量",
                )
                continue
            confirmed = match is not None and match["reason"] == "matched"
            score = match["score"] if match is not None else None
            _require(
                (brand is not None) == confirmed
                and (match is None or match["brand_id"] == brand)
                and (not confirmed or (score is not None and match.get("best_id") in (None, brand)))
                and (score is None or (type(score) in (int, float) and -1 <= score <= 1)),
                "品牌归属与原检索决定或分数冲突",
            )
            _require(
                cid in evidence
                and evidence[cid]["brand_id"] == brand
                and evidence[cid]["score"] == max(0.0, score or 0.0)
                and evidence[cid]["evidence_ref"] == f"frame:{row['frame_index']}",
                "帧内候选和原报告证据不一致",
            )
            valid.append(
                _inside(TrackCandidate(cid, brand, item["quad"], item["quality"]["quality"]), row)
            )
            used.add(cid)
        yield TrackFrame(*(row[k] for k in _FIELDS), tuple(valid))
    _require(used == set(evidence), "核验包存在缺失的四角记录")


def _annotations(data, facts):
    _require(
        set(data) == {"schema", "video_id", "frames_sha256", "frames"}
        and data["schema"] == "football-track-truth-v1"
        and data["video_id"] == facts["job"]["video_id"]
        and data["frames_sha256"] == facts["summary"]["frames_sha256"]
        and type(data["frames"]) is list
        and len(data["frames"]) == len(facts["frames"]),
        "真值须绑定同一播出、帧清单摘要和所有观察帧",
    )
    for row, original in zip(data["frames"], facts["frames"], strict=True):
        _require(
            set(row) == {*_FIELDS, "objects"} and type(row["objects"]) is list,
            "真值每帧须显式列出 objects，拒绝缺失标注",
        )
        objects = []
        for item in row["objects"]:
            _require(
                set(item) == {"track_id", "brand_id", "quad"}, "人工标注字段不完整或有多余字段"
            )
            objects.append(
                _inside(
                    TrackCandidate(item["track_id"], item["brand_id"], item["quad"], 1), original
                )
            )
        yield TrackFrame(*(row[k] for k in _FIELDS), tuple(objects))


def _replay(root, pin, ref, truth, min_iou, eval_iou):
    verify_bundle(root, manifest_sha256=pin)
    listed, _ = _listed(root, pin)
    facts, _ = _read(_local(root / "facts.json"), listed["facts.json"])
    summary = facts["summary"]
    media = summary["media"]
    labels = truth_pin = None
    if truth is not None:
        data, truth_pin = _read(truth)
        labels = _annotations(data, facts)
    result = compare_tracks(
        facts["job"]["video_id"], _observations(facts), labels, min_iou=min_iou, eval_iou=eval_iou
    )
    different = []
    for row, original in zip(result["frames"], facts["frames"], strict=True):
        for key in ("width", "height", "source_ms", "gap_before_ms", "end_estimated"):
            row[key] = original[key]
        replay = row["variants"]["brand_iou"]["points"]
        expected = [
            {
                k: p[k]
                for k in (
                    "candidate_id",
                    "track_id",
                    "brand_id",
                    "association_iou",
                    "candidate_ids",
                )
            }
            for p in original["tracks"]
        ]
        if digest(replay) != digest(expected):
            different.append(row["frame_index"])
    result["source"] = {
        "license_ref": ref,
        "manifest_sha256": pin,
        "truth_sha256": truth_pin,
        "frames_sha256": summary["frames_sha256"],
        "source_sha256": summary.get("source_sha256"),
        "report_sha256": facts["report_sha256"],
        "revision": facts["job"]["revision"],
        "acceptance_sha256": digest(facts["acceptance"])
        if facts["acceptance"] is not None
        else None,
        "kind": media["kind"],
        "time_base": media.get("time_base"),
        "clock_estimated": media.get("clock_estimated"),
        "calibrated": summary.get("calibrated"),
        "coverage_complete": summary.get("coverage_complete"),
        "different_baseline_frames": different,
    }
    _safe(result)
    return result


def replay_tracks(
    bundle: Path,
    *,
    manifest_sha256: str,
    authorization_ref: str,
    target: Path,
    truth: Path | None = None,
    min_iou: float = 0.25,
    eval_iou: float = 0.5,
    verify_sha256: str | None = None,
) -> str:
    """通过独立摘要核验原包。新建独立结果目录，或在只读模式下重新计算并比对已保存结果。"""
    try:
        _require(
            isinstance(manifest_sha256, str) and DIGEST.fullmatch(manifest_sha256),
            "需要独立保存的原核验包清单摘要",
        )
        _require(
            isinstance(authorization_ref, str) and NAME_RE.fullmatch(authorization_ref),
            "需要画面授权记录编号",
        )
        root, destination = _local(bundle), _local(target)
        labels = _local(truth) if truth is not None else None
        _require(
            root.is_dir()
            and not destination.is_relative_to(root)
            and (labels is None or (labels.is_file() and not labels.is_relative_to(root))),
            "原核验包、人工标注和结果须独立存放",
        )
        if verify_sha256 is not None:
            _require(
                isinstance(verify_sha256, str)
                and DIGEST.fullmatch(verify_sha256)
                and destination.is_dir()
                and {p.name for p in destination.iterdir()} == {"tracks.json"},
                "复核须提供摘要及原轨迹结果目录",
            )
            prior, _ = _read(_local(destination / "tracks.json"), verify_sha256)
        else:
            _require(not destination.exists(), "请指定新的轨迹结果目录")
        result = _replay(root, manifest_sha256, authorization_ref, labels, min_iou, eval_iou)
        if verify_sha256 is not None:
            _require(digest(prior) == digest(result), "轨迹重算和原结果不一致")
            return verify_sha256
        with new_output(destination) as folder:
            write_json(folder / "tracks.json", result)
            return hash_file(folder / "tracks.json")
    except ImportError:
        raise ConfigError("轨迹重放需要 NumPy 和 OpenCV", hint="uv sync --extra infer") from None
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        RecursionError,
        ArithmeticError,
    ):
        raise ConfigError("轨迹复核失败，请检查原核验包、清单、标注和时序") from None

"""Read the complete video clock independently and reconcile a verified exposure export."""

from __future__ import annotations

import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.event_audit import _load_sample, _local
from pitchside_ads.football.event_truth import require


def _decode_pts(output: bytes, *, relative_clock: bool) -> tuple[list[int], str, int]:
    """Use rational stream ticks, including nonzero offsets, before rounding to milliseconds."""
    ticks = []
    bases = []
    origin = None
    try:
        for line in output.splitlines():
            if line.startswith(b"pts="):
                ticks.append(int(line[4:]))
            elif line.startswith(b"start_pts=") and line != b"start_pts=N/A":
                origin = int(line[10:])
            elif line.startswith(b"time_base="):
                bases.append(Fraction(line[10:].decode("ascii")))
        require(len(bases) == 1 and bases[0] > 0 and ticks, "缺少单一视频时间基准或帧时间戳")
        unit = bases[0] * 1000
        # Only OpenCV can reset timestamps. Never infer an offset by fitting report samples.
        if relative_clock and ticks[0]:
            require(origin == ticks[0], "相对时钟必须有与首帧一致的原片流起点")
            offset = ticks[0]
        else:
            offset = 0
        return [round((tick - offset) * unit) for tick in ticks], str(bases[0]), offset
    except (ValueError, ZeroDivisionError) as exc:
        raise ConfigError("无法解析视频时间基准或逐帧 PTS") from exc


def _probe(video: Path, *, relative_clock: bool):
    # No audio, network protocols, best-effort timestamp substitution or frame-rate interpolation.
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-show_optional_fields",
            "always",
            "-show_entries",
            "frame=pts:stream=time_base,start_pts",
            "-of",
            "default=noprint_wrappers=1",
            "-i",
            str(video),
        ],
        capture_output=True,
        check=False,
    )
    require(not result.returncode and not result.stderr.strip(), "ffprobe 未完整解码原片")
    return _decode_pts(result.stdout, relative_clock=relative_clock)


def _reconcile(facts, rows, pts, max_gap_ms):
    media = facts["summary"]["media"]
    frames, report = facts["frames"], facts["report"]
    require(
        type(max_gap_ms) is int and max_gap_ms > 0,
        "须提供原任务的正整数断档阈值",
    )
    require(
        media["stop_reason"] == "eof"
        and not media["clock_estimated"]
        and not media["duration_limited"]
        and not media["declared_mismatch"]
        and len(pts) == media["decoded_frames"] > 0
        and len(rows) == len(frames) == media["sampled_frames"] > 0
        and pts[0] == media["first_ms"]
        and pts[-1] == media["last_ms"],
        "全片解码数、采样数、首尾 PTS 或结束状态不符",
    )
    gaps = []
    for i in range(1, len(pts)):
        delta = pts[i] - pts[i - 1]
        require(delta > 0, "原片毫秒 PTS 重复或倒退")
        if delta > max_gap_ms:
            gaps.append((pts[i - 1], pts[i]))
    cursor = pts[0]
    excluded = Counter()
    sampled_gaps = []
    observed = 0
    for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
        index, start, end = frame["frame_index"], frame["start_ms"], frame["end_ms"]
        require(
            0 <= index < len(pts)
            and pts[index] == frame["source_ms"] == start
            and cursor <= start < end
            and start - cursor == frame["gap_before_ms"],
            "采样帧、半开区间或缺口与原片 PTS 不符",
        )
        if start > cursor:
            sampled_gaps.append((cursor, start))
        if frame["end_estimated"]:
            require(
                i == len(frames) - 1 and pts[-1] < end <= pts[-1] + max_gap_ms,
                "仅允许最后一个采样区间含估算尾帧",
            )
        else:
            require(end <= pts[-1], "实测区间超过最后一个 PTS")
        observed += end - start
        if row.unavailable:
            excluded[row.unavailable] += end - start
        cursor = end
    require(gaps == sampled_gaps, "原片断档与报告缺口不一致")
    gap_ms = sum(end - start for start, end in gaps)
    require(
        cursor >= pts[-1]
        and observed == report["observed_ms"]
        and observed + gap_ms == cursor - pts[0],
        "曝光报告与原片时间范围不守恒",
    )
    return {
        "decoded_frames": len(pts),
        "sampled_frames": len(frames),
        "sample_fps": media["sample_fps"],
        "first_pts_ms": pts[0],
        "last_pts_ms": pts[-1],
        "end_ms": cursor,
        "estimated_tail_ms": cursor - pts[-1],
        "max_gap_ms": max_gap_ms,
        "gaps": [{"start_ms": a, "end_ms": b} for a, b in gaps],
        "gap_ms": gap_ms,
        "excluded_observation_ms": dict(excluded),
        "eligible_before_annotation_ms": observed - sum(excluded.values()),
        "report": {
            key: report[key]
            for key in (
                "observed_ms",
                "board_visible_ms",
                "empty_board_ms",
                "known_ms",
                "unknown_ms",
            )
        },
    }


def audit_recording(*, video, bundle, manifest_sha256, video_id, max_gap_ms):
    """Verify whole-file timing, without asserting that the recording contains an entire match."""
    try:
        path = _local(video)
        facts, rows = _load_sample(
            dict(bundle=bundle, manifest_sha256=manifest_sha256, video_id=video_id)
        )
        source = facts["summary"]["source_sha256"]
        require(path.is_file() and hash_file(path) == source, "原片与核验包来源摘要不一致")
        media = facts["summary"]["media"]
        pts, time_base, offset = _probe(
            path, relative_clock=media["time_base"] == "opencv_pos_msec" and media["first_ms"] == 0
        )
        require(hash_file(path) == source, "核对期间原片发生变化")
        return {
            "schema": "football-file-timing-v1",
            "video_id": video_id,
            "source_sha256": source,
            "manifest_sha256": manifest_sha256,
            "stream_time_base": time_base,
            "stream_offset_ticks": offset,
            "full_match_verified": False,
            "exposure_accuracy_verified": False,
            **_reconcile(facts, rows, pts, max_gap_ms),
        }
    except FileNotFoundError as exc:
        raise ConfigError("请检查原片、核验包及本地 ffprobe 可执行文件") from exc
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise ConfigError("无法完成原片与曝光包核对") from exc

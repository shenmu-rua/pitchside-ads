"""G33/D07/Q07/Q08 事件核验包只读审计。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.event_study import evaluate_timeline
from pitchside_ads.football.event_truth import require, validate_truth
from pitchside_ads.football.export_verify import (
    DIGEST,
    _safe,
    digest,
    verify_bundle,
)


def _require(ok, message):
    if not ok:
        raise ConfigError(message)


def _local(path):
    _require(isinstance(path, (str, Path)), "只接受本机事件核验路径")
    p = Path(path)
    _require(not p.is_absolute() or p.drive, "必须指定本机路径")
    _require(
        ".." not in p.parts and not str(p).startswith(("\\", "//")),
        "路径不能越过本机核验目录",
    )
    return p.resolve()


def _read(path, pin=None):
    p = _local(path)
    _require(p.is_file() and p.stat().st_nlink == 1, "核验文件必须是普通独立文件")
    raw = p.read_bytes()
    actual = hash_file(p)
    _require(pin is None or actual == pin, "核验文件摘要与计划不符")
    try:

        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError
            return result

        data = json.loads(
            raw.decode("utf8"),
            object_pairs_hook=unique,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError()),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        raise ConfigError("事件核验文件不是有效 JSON") from None
    _safe(data)
    return data, actual


def _plan(path, pin):
    data, actual = _read(path, pin)
    keys = {
        "schema",
        "study_id",
        "license_ref",
        "truth_sha256",
        "samples",
        "min_iou",
        "rules",
        "changes",
    }
    _require(
        set(data) == keys and data["schema"] == "football-event-plan-v1",
        "研究计划字段或版本无效",
    )
    _require(
        re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", data["study_id"])
        and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", data["license_ref"]),
        "计划编号或授权记录无效",
    )
    _require(
        DIGEST.fullmatch(data["truth_sha256"])
        and type(data["samples"]) is list
        and 1 <= len(data["samples"]) <= 8,
        "计划须绑定一至八份原始包",
    )
    _require(
        type(data["min_iou"]) in (int, float)
        and 0 < data["min_iou"] <= 1
        and type(data["min_iou"]) is not bool
        and type(data["rules"]) is dict
        and type(data["changes"]) is list,
        "计划阈值或规则无效",
    )
    _require(
        set(data["rules"])
        == {
            "version",
            "min_score",
            "min_area_ratio",
            "min_clarity",
            "min_duration_ms",
            "full_area_ratio",
            "position_floor",
            "clutter_penalty",
        },
        "计划规则字段必须完整匹配基线规则",
    )
    _require(len(data["changes"]) <= 12, "规则情景过多")
    seen = set()
    for item in data["changes"]:
        _require(
            type(item) is dict
            and set(item) == {"field", "value"}
            and item["field"] in data["rules"]
            and item["field"] != "version"
            and type(item["value"]) in (int, float)
            and type(item["value"]) is not bool
            and item["field"] not in seen,
            "计划包含未登记或重复规则",
        )
        seen.add(item["field"])
    rows = []
    ids = set()
    for item in data["samples"]:
        _require(
            type(item) is dict
            and set(item)
            <= {"video_id", "sample_fps", "manifest_sha256", "elapsed_ms", "timing_ref"}
            and {"video_id", "sample_fps", "manifest_sha256"} <= set(item),
            "样本绑定字段不完整",
        )
        if "elapsed_ms" in item or "timing_ref" in item:
            _require(
                type(item.get("elapsed_ms")) is int
                and item["elapsed_ms"] >= 0
                and type(item.get("timing_ref")) is str
                and item["timing_ref"].strip(),
                "样本耗时记录必须同时提供非负整数和说明",
            )
        _require(
            re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", item["video_id"])
            and type(item["sample_fps"]) in (int, float)
            and 0 < item["sample_fps"] <= 1000
            and DIGEST.fullmatch(item["manifest_sha256"])
            and item["video_id"] not in ids,
            "样本播出编号、采样率或清单摘要无效",
        )
        ids.add(item["video_id"])
        rows.append(item)
    return data, actual


def inspect_truth(path):
    truth, pin = _read(path)
    checked = validate_truth(truth)
    return {
        "mode": checked["mode"],
        "diagnostic_only": True,
        "truth_sha256": pin,
        "sheet_sha256": [
            sheet["sha256"] for sheet in checked["references"] if sheet["role"] == "annotation"
        ],
        "source": checked["source"],
        "limitations": checked["limitations"],
    }


def _positive_coverage(events, intervals):
    """同品牌标注取并集。只统计已标注正例内的报告覆盖，保留未覆盖区间。"""

    def union(rows):
        spans = []
        for start, end in sorted((r["start_ms"], r["end_ms"]) for r in rows):
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(end, spans[-1][1])
            else:
                spans.append([start, end])
        return spans

    expected = union(events)
    reported = union(intervals)
    gaps = []
    i = 0
    for start, end in expected:
        cursor = start
        while i < len(reported) and reported[i][0] < end:
            a, b = reported[i]
            if a > cursor:
                gaps.append([cursor, a])
            cursor = max(cursor, b)
            if b > end:
                break
            i += 1
        if cursor < end:
            gaps.append([cursor, end])
    total = sum(b - a for a, b in expected)
    missed = sum(b - a for a, b in gaps)
    return dict(visible_ms=total, covered_ms=total - missed, missed_ms=missed, gaps_ms=gaps)


def _gap_context(gaps, frames):
    """按采样帧记录漏计期间的全画面状态，不推断具体广告位的漏检原因。"""
    totals = defaultdict(int)
    cursor = 0
    for start, end in gaps:
        pos = start
        while cursor < len(frames) and frames[cursor]["start_ms"] < end:
            frame = frames[cursor]
            left = max(pos, frame["start_ms"])
            right = min(end, frame["end_ms"])
            if right > left:
                totals["unobserved"] += left - pos
                totals[frame["logo_status"]] += right - left
                pos = right
            if frame["end_ms"] > end:
                break
            cursor += 1
        totals["unobserved"] += end - pos
    return {key: value for key, value in totals.items() if value}


def positive_coverage(bundle, truth, manifest_sha256):
    """按报告修订核对正例时间。保留复核结果，不参与自动模型评测。"""
    raw, pin = _read(truth)
    checked = validate_truth(raw)
    source = checked["source"]
    _require(checked["mode"] != "unresolved", "双份标注尚未仲裁")
    sheet = checked["references"][-1]
    events = defaultdict(list)
    for clip in sheet["clips"]:
        for event in clip["events"]:
            events[event["brand_id"]].append(event)
    _require(events, "没有已标注的品牌正例")
    _require(isinstance(manifest_sha256, str) and DIGEST.fullmatch(manifest_sha256), "清单摘要无效")
    try:
        data, _ = _load_sample(
            dict(bundle=bundle, manifest_sha256=manifest_sha256, video_id=source["broadcast_id"])
        )
        summary = data["summary"]
        media = summary["media"]
        _require(
            data["job"]["match_id"] == source["match_id"]
            and summary["source_sha256"] == source["source_sha256"]
            and media["time_base"] == source["time_base"]
            and media["clock_estimated"] is False
            and data["frames"][0]["start_ms"] <= source["start_ms"]
            and data["frames"][-1]["end_ms"] >= source["end_ms"],
            "来源、时钟或标注范围不匹配",
        )
        report = data["report"]
        by_brand = {b["brand_id"]: b["intervals"] for b in report["brands"]}
        brands = {}
        for brand, rows in events.items():
            stats = _positive_coverage(rows, by_brand.get(brand, []))
            stats["gap_frame_status_ms"] = _gap_context(stats["gaps_ms"], data["frames"])
            brands[brand] = stats
        return dict(
            diagnostic_only=True,
            scope="positive_brand_time_only",
            source=source,
            truth_sha256=pin,
            manifest_sha256=manifest_sha256,
            revision=data["job"]["revision"],
            reviews=len(report["reviews"]),
            limitations=checked["limitations"],
            brands=brands,
        )
    except (ValueError, KeyError, TypeError, IndexError, OSError, AttributeError, RecursionError):
        raise ConfigError("正例核对失败，请检查报告包与清单") from None


def _load_sample(item):
    root = _local(item["bundle"])
    _require(root.is_dir(), "找不到独立事件核验包")
    verify_bundle(root, manifest_sha256=item["manifest_sha256"])
    data, _ = _read(root / "facts.json", None)
    from pitchside_ads.football.export import _replay

    _replay(data)
    _semantic_check(data)
    _require(data["job"]["video_id"] == item["video_id"], "样本播出编号与报告包不一致")
    _require(
        data["summary"]["media"]["kind"] == "file"
        and data["summary"]["media"]["time_base"] in ("pts", "opencv_pos_msec"),
        "事件比较只接受有源时间戳的录像包",
    )
    rows = []
    for frame in data["frames"]:
        from pitchside_ads.football.event_study import TimedObservation
        from pitchside_ads.football.exposure import Candidate, Observation

        candidates = []
        for logo in frame["logos"]:
            if logo["reasons"]:
                continue
            match = logo.get("match") or {}
            brand = logo.get("brand_id") if match.get("reason") == "matched" else None
            score = max(0.0, match.get("score") or 0.0)
            q = logo["quality"]
            candidates.append(
                Candidate(
                    logo["id"],
                    brand,
                    score,
                    q["area_ratio"],
                    q["position"],
                    q["clarity"],
                    f"frame:{frame['frame_index']}",
                )
            )
        media = data["summary"]["media"]
        stages = data["summary"].get("stages", {})
        models = data.get("models") or {}
        if frame["source_ms"] is None:
            unavailable = "missing_timestamp"
        elif frame["end_estimated"]:
            unavailable = "estimated_end"
        elif media.get("clock_estimated") is not False:
            unavailable = "unverified_clock"
        elif frame["skipped_tiles"] or frame["ignored_components"]:
            unavailable = "incomplete_search"
        elif stages.get("brand") in ("no_gallery", "no_logo_model") or (
            stages.get("brand") == "unknown" and not (models.get("brand") or {}).get("enabled")
        ):
            unavailable = "not_searched"
        else:
            unavailable = None
        rows.append(
            TimedObservation(
                frame["frame_index"],
                Observation(
                    frame["start_ms"],
                    frame["end_ms"],
                    str(frame["cut_id"]),
                    frame["board_pixels"] > 0,
                    tuple(candidates),
                ),
                unavailable,
            )
        )
    return data, rows


def _semantic_check(data):
    """Check relationships that a re-signed manifest cannot establish."""
    frames = data["frames"]
    summary = data["summary"]
    media = summary["media"]
    observations = data.get("observations")
    _require(type(observations) is list, "核验包必须保留逐帧原始观察")
    gaps = sum(bool(frame["gap_before_ms"]) for frame in frames)
    gap_ms = sum(frame["gap_before_ms"] for frame in frames)
    _require(
        all(
            type(frame["gap_before_ms"]) is int
            and frame["gap_before_ms"] >= 0
            and (frame["source_ms"] is None or frame["source_ms"] == frame["start_ms"])
            and type(frame["skipped_tiles"]) is int
            and type(frame["ignored_components"]) is int
            for frame in frames
        ),
        "帧时间、检索计数或来源时间不一致",
    )
    _require(
        summary.get("gaps", gaps) == gaps
        and summary.get("gap_ms", gap_ms) == gap_ms
        and media.get("gaps", gaps) == gaps
        and media.get("gap_ms", gap_ms) == gap_ms,
        "报告断档统计与帧证据不一致",
    )
    evidence = data["report"]["evidence"]
    frame_ids = set()
    for frame in frames:
        decisions = []
        for index, logo in enumerate(frame["logos"]):
            cid = f"frame:{frame['frame_index']}:logo:{index}"
            _require(logo.get("id") == cid and cid not in frame_ids, "帧内候选编号不一致")
            reasons = logo.get("reasons")
            _require(type(reasons) is list, "候选拒绝原因无效")
            if reasons:
                _require(
                    logo.get("brand_id") is None
                    and logo.get("match") is None
                    and logo.get("quality") is None,
                    "拒绝候选不能携带品牌或质量记录",
                )
                continue
            frame_ids.add(cid)
            match = logo.get("match")
            quality = logo.get("quality")
            _require(type(match) is dict and type(quality) is dict, "候选检索或质量记录缺失")
            brand = logo.get("brand_id")
            reason = match.get("reason")
            confirmed = reason == "matched"
            _require(
                (brand is not None) == confirmed
                and match.get("brand_id") == brand
                and (not confirmed or match.get("best_id") in (None, brand))
                and (
                    confirmed
                    or reason
                    in (
                        "low_score",
                        "no_gallery",
                        "uncalibrated",
                        "low_margin",
                        "tie",
                        "single_brand",
                        "edge_review",
                        "vote_review",
                    )
                )
                and logo.get("review_reason")
                == {"edge_review": "tile_edge", "vote_review": "board_vote"}.get(reason)
                and match.get("score") is not None,
                "品牌归属与检索决定不一致",
            )
            item = evidence.get(cid)
            _require(
                item is not None
                and item.get("brand_id") == brand
                and item.get("score") == max(0.0, match.get("score") or 0.0)
                and item.get("area_ratio") == quality.get("area_ratio")
                and item.get("position") == quality.get("position")
                and item.get("clarity") == quality.get("clarity")
                and item.get("evidence_ref") == f"frame:{frame['frame_index']}"
                and item.get("start_ms") == frame["start_ms"]
                and item.get("end_ms") == frame["end_ms"]
                and item.get("cut_id") == str(frame["cut_id"]),
                "帧候选与报告证据不一致",
            )
            decisions.append(reason)
        if not decisions:
            expected_status = "no_logo" if frame.get("board_visible") else "no_board"
        elif all(reason == "no_gallery" for reason in decisions):
            expected_status = "no_gallery"
        elif "matched" not in decisions:
            expected_status = "unknown"
        else:
            expected_status = "recognized" if set(decisions) == {"matched"} else "mixed"
        _require(frame.get("brand_status") == expected_status, "帧品牌状态与候选不一致")
    _require(set(frame_ids) == set(evidence), "帧候选集合与报告证据不一致")
    # The exported model snapshot must remain coherent with observed matches.
    models = data.get("models") or {}
    brand_model = models.get("brand") or {}
    if brand_model.get("enabled"):
        threshold = brand_model.get("threshold")
        margin = brand_model.get("margin")
        matches = [
            logo["match"]
            for frame in frames
            for logo in frame["logos"]
            if not logo.get("reasons")
            and logo.get("match")
            and logo["match"].get("reason") == "matched"
        ]
        _require(
            all(
                threshold is None or match.get("score") is None or match["score"] >= threshold
                for match in matches
            )
            and all(
                margin is None or match.get("margin") is None or match["margin"] >= margin
                for match in matches
            ),
            "品牌模型阈值与逐帧检索结果不一致",
        )


def audit_events(*, bundles, truth, plan, plan_sha256, target, verify_sha256=None):
    try:
        ppath = _local(plan)
        target = _local(target)
        _require(not target.exists() or verify_sha256 is not None, "事件结果目录必须全新")
        plan_data, plan_pin = _plan(ppath, plan_sha256)
        truth_data, truth_pin = _read(truth, plan_data["truth_sha256"])
        checked = validate_truth(truth_data)
        source_hash, match_id, time_base, bounds = _source_info(bundles, plan_data["samples"])
        _require(
            checked["source"]["source_sha256"] == source_hash
            and checked["source"]["match_id"] == match_id
            and checked["source"]["time_base"] == time_base
            and (checked["source"]["start_ms"], checked["source"]["end_ms"]) == bounds,
            "人工真值和样本来源摘要、比赛或时间范围不一致",
        )
        _require(
            len(bundles) == len(plan_data["samples"])
            and all(_local(path).is_dir() for path in bundles),
            "样本目录数量或路径无效",
        )
        rows = []
        samples = []
        roots = []
        for item, path in zip(plan_data["samples"], bundles, strict=True):
            item = {**item, "bundle": path}
            facts, observations = _load_sample(item)
            roots.append(_local(path))
            rows.append(observations)
            source = facts["summary"]
            _require(
                source["media"].get("sample_fps") == item["sample_fps"],
                "计划采样率与核验包实际采样率不一致",
            )
            samples.append(
                {
                    "video_id": item["video_id"],
                    "source": {
                        "video_id": item["video_id"],
                        "source_sha256": source["source_sha256"],
                        "time_base": source["media"]["time_base"],
                        "sample_fps": item["sample_fps"],
                        "manifest_sha256": item["manifest_sha256"],
                        "elapsed_ms": item.get("elapsed_ms"),
                        "timing_ref": item.get("timing_ref"),
                        "ignored_reviews": len(facts["report"]["reviews"]),
                    },
                    "_comparison": _comparison_signature(facts),
                }
            )
        result = {
            "schema": "football-event-study-v1",
            "study_id": plan_data["study_id"],
            "plan_sha256": plan_pin,
            "truth_sha256": truth_pin,
            "diagnostic_only": True,
            "samples": samples,
            "sampling_comparisons": [],
            "limitations": checked["limitations"],
        }
        for index, (_item, obs) in enumerate(zip(plan_data["samples"], rows, strict=True)):
            study = evaluate_timeline(
                truth_data,
                obs,
                rules=_rules(plan_data["rules"]),
                min_iou=plan_data["min_iou"],
                changes=plan_data["changes"],
            )
            study["source_binding"] = "verified_package"
            study["source_sha256"] = samples[index]["source"]["source_sha256"]
            samples[index]["study"] = study
        result["sampling_comparisons"] = _compare(samples, plan_data)
        for root in roots:
            _require(not target.is_relative_to(root), "事件结果必须存放在所有输入包之外")
        _safe(result)
        output = target / "events.json"
        if verify_sha256 is not None:
            _require(
                target.is_dir() and {p.name for p in target.iterdir()} == {"events.json"},
                "复核目录必须只含事件结果",
            )
            old, _ = _read(output, verify_sha256)
            _require(digest(old) == digest(result), "事件重算与已保存结果不一致")
            return verify_sha256
        target.mkdir(parents=True)
        write_json(output, result)
        return hash_file(output)
    except ConfigError:
        raise
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        raise ConfigError("事件核验失败，请检查来源、人工表、计划、核验包和结果目录") from None


def _source_info(bundles, samples):
    hashes = []
    matches = []
    clocks = []
    bounds = []
    for path, item in zip(bundles, samples, strict=True):
        data, _ = _load_sample({**item, "bundle": path})
        hashes.append(data["summary"]["source_sha256"])
        matches.append(data["job"]["match_id"])
        clocks.append(data["summary"]["media"]["time_base"])
        bounds.append(
            (
                data["summary"]["media"].get("first_ms"),
                data["frames"][-1]["end_ms"],
            )
        )
    require(
        hashes and len(set(hashes)) == 1 and len(set(matches)) == 1 and len(set(clocks)) == 1,
        "各采样包没有绑定同一源文件、比赛或时间基准",
    )
    return hashes[0], matches[0], clocks[0], bounds[0]


def _rules(data):
    from pitchside_ads.football.exposure import Rules

    try:
        return Rules(**data)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        raise ConfigError("计划规则无效") from None


def _compare(samples, plan):
    by_source = defaultdict(list)
    for sample in samples:
        by_source[sample["source"]["source_sha256"]].append(sample)
    pairs = []
    for group in by_source.values():
        for base in group:
            for sample in group:
                if sample is base or sample["source"]["sample_fps"] <= base["source"]["sample_fps"]:
                    continue
                same = sample["source"]["time_base"] == base["source"]["time_base"]
                diagnostic = None
                if same:
                    base_meta = base.get("_comparison", {})
                    sample_meta = sample.get("_comparison", {})
                    limitations = []
                    if base_meta.get("schedule") == sample_meta.get("schedule"):
                        limitations.append("same_schedule")
                    if base_meta.get("models") != sample_meta.get("models"):
                        limitations.append("model_changed")
                    if base_meta.get("sampling") != sample_meta.get("sampling"):
                        limitations.append("sampling_changed")
                    if base_meta.get("quality") != sample_meta.get("quality"):
                        limitations.append("quality_changed")
                    if base_meta.get("gaps") or sample_meta.get("gaps"):
                        limitations.append("gaps_present")
                    if not base_meta.get("models_present") or not sample_meta.get("models_present"):
                        limitations.append("missing_model_record")
                    base_metrics = _baseline_metrics(base)
                    sample_metrics = _baseline_metrics(sample)
                    comparable = (
                        not limitations and base_metrics is not None and sample_metrics is not None
                    )
                    diagnostic = {
                        "baseline_video_id": base["video_id"],
                        "video_id": sample["video_id"],
                        "vs_baseline": (
                            _brand_deltas(base_metrics, sample_metrics) if comparable else None
                        ),
                        "limitations": limitations
                        if limitations
                        else ([] if comparable else ["sampling_baselines_not_same_timing_model"]),
                    }
                pairs.append(
                    {
                        "baseline_video_id": base["video_id"],
                        "video_id": sample["video_id"],
                        "diagnostics": [diagnostic],
                    }
                )
    return pairs


def _baseline_metrics(sample):
    try:
        return sample["study"]["references"][0]["categories"][0]["scenarios"][0]["metrics"]
    except (KeyError, IndexError, TypeError):
        return None


def _brand_deltas(before, after):
    from pitchside_ads.football.event_study import brand_deltas

    return brand_deltas(before, after)


def _comparison_signature(facts):
    frames = facts["frames"]
    config = facts.get("models") or {}
    media = facts["summary"]["media"]
    return {
        "schedule": [[f["start_ms"], f["end_ms"], f["cut_id"]] for f in frames],
        "gaps": bool(facts["summary"].get("gaps") or facts["summary"].get("gap_ms")),
        "models": digest(config),
        "models_present": bool(config.get("board") and config.get("logo") and config.get("brand")),
        "sampling": digest(
            {
                "time_base": media.get("time_base"),
                "max_gap_ms": facts.get("sampling", {}).get("max_gap_ms"),
                "max_duration_ms": facts.get("sampling", {}).get("max_duration_ms"),
            }
        ),
        "quality": digest(
            sorted(
                {
                    digest(
                        {
                            "version": logo.get("quality", {}).get("version"),
                            "parameters": logo.get("quality", {}).get("parameters"),
                        }
                    )
                    for frame in frames
                    for logo in frame.get("logos", [])
                }
            )
        ),
    }

"""离线核对解压后的足球报告与清单。只依赖 Python 3.12 标准库。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from io import StringIO
from itertools import pairwise
from pathlib import Path

IMAGES = ("original", "overlay", "mask")
TABLES = (
    "frames",
    "brands",
    "intervals",
    "segments",
    "charges",
    "evidence",
    "reviews",
    "rates",
    "exceptions",
    "audit",
    "limitations",
    "decisions",
)
MANIFEST = "SHA256SUMS"
DIGEST = re.compile(r"[0-9a-f]{64}")


V1 = "football-report-package-v1"
V2 = "football-report-package-v2"
_CLIPS = {
    "defd902ee147a3a390412b028462849c259b38b08c25d6125662d7360eaf70b8": "2022 FIFA World Cup's first goal by Enner Valencia of Ecuador against Qatar.webm",
    "f19f0fc631b88e6abe04db5fa172fc313c2749f43b421d97319bcf82a89911e9": "Japanese players celebrating goals against Germany at the FIFA World Cup 2022.webm",
}
_ROLES = ("board", "logo", "brand")
_MEDIA_INTS = [
    "width",
    "height",
    "declared_frames",
    "decoded_frames",
    "sampled_frames",
    "coalesced_frames",
    "dropped_tails",
    "first_ms",
    "last_ms",
    "cuts",
    "gaps",
    "gap_ms",
    "disconnects",
    "retries",
    "reconnects",
]
_MEDIA_FLAGS = ("clock_estimated", "declared_mismatch", "duration_limited")
_SUMMARY_INTS = [
    "gap_ms",
    "gaps",
    "evidence_bytes",
    "max_evidence_bytes",
    "missing_evidence_frames",
    "board_visible_frames",
    "estimated_end_frames",
    "unsearched_ms",
    "unknown_brand_ms",
]
_SUMMARY_FLAGS = ("calibrated", "coverage_complete", "evidence_complete")
_MODEL_BASE = [
    "source",
    "model",
    "calibration",
    "thresholds_from",
    "task",
    "predictor",
    "arch",
    "imgsz",
    "geometry",
    "part",
    "simulated",
    "threshold",
    "operator",
    "weights_sha256",
    "dataset",
    "dataset_fp",
    "split_fp",
    "half",
    "card_sha256",
    "calibration_sha256",
]
_STATUS = {
    "template": "本场商业模板与旋转框联合识别，未经跨场校准，仅供复核试算。",
    "image": "单图不计时、不计价。",
    "no_logo_model": "未启用标志检测，品牌曝光与估值未评估。栏面可见时长不能代替品牌曝光。",
    "no_gallery": "未启用品牌检索，品牌曝光与估值未评估。标志候选不代表已确认品牌。",
    "no_thresholds": "品牌检索缺少判定阈值，品牌曝光与估值未评估。",
    "single_brand": "图库只有一个品牌，无法比较候选分差，品牌曝光与估值未评估。",
    "not_recorded": "缺少品牌评估记录，品牌曝光与估值未评估。",
    "manual": "未执行有效的自动品牌归属。仅计入人工复核确认的区间，其他时段未评估。",
    "recorded": "仅列已记录的品牌结果。历史任务未完整记录检索条件。",
    "evaluated": "已启用标志检测和品牌检索。结果仅适用于已观察区间及当前规则。",
}


_PRIVATE = re.compile(
    r"(?i)(?:[a-z]:[\\/]|\\|(?:[a-z][a-z0-9+.-]*):/{2}|(?:^|[\s'\"=:(：])(?:/|\.\./|~/)"
    r"|(?:\bwww\.|\b(?:file|https?|rtsp):/|\bmailto:)"
    r"|\b(?:bearer\s+\S+|(?:api[_-]?key|password|access[_-]?token|secret)\s*[:=]))"
)
_SECRET = re.compile(
    r"(?i)(?:^|[_-])(?:api[_-]?key|token|secret|password|authorization|cookie|credential|private[_-]?key)(?:$|[_-])"
)


def _safe(value) -> None:
    if isinstance(value, dict):
        for name, item in value.items():
            check(type(name) is str and not _SECRET.search(name), "报告中不能携带凭据字段")
            _safe(name)
            _safe(item)
    elif isinstance(value, list):
        for item in value:
            _safe(item)
    elif isinstance(value, str):
        check(
            not _PRIVATE.search(value)
            and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]", value),
            "报告记录内存在敏感路径、地址、凭据或控制字符",
        )
    else:
        check(type(value) in (type(None), int, float, bool), "报告必须只包含普通 JSON 值")


def _unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "JSON 字段名重复")
    return result


def _number(value, *, lo=0, hi=None, integer=False):
    check(
        (type(value) is int or (not integer and type(value) is float))
        and value >= lo
        and (hi is None or value <= hi),
        "数值超出可用范围",
    )
    return value


def _selected(data, keys, validate):
    selected = {}
    for name in keys:
        if name in data:
            value = data[name]
            if value is not None:
                validate(value)
            selected[name] = value
    return selected


def _flag(value):
    check(type(value) is bool, "布尔值无效")


def _count(value):
    return _number(value, integer=True)


def _device(value):
    check(
        re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?|[0-9]+", value),
        "设备格式无效",
    )
    return value


def _detector(data, role, device):
    if data is None:
        return None
    check(type(data) is dict, "模型记录格式无效")
    # 只有标识符的历史任务没有可核对的校准记录，不对标识符做猜测。
    if not any(k in data for k in ("source", "model", "weights_sha256", "calibration")):
        return None
    fields = list(_MODEL_BASE)
    if data["source"] == "validation":
        fields.extend(("run_sha256", "train_sha256"))
    else:
        check(data["source"] == "bundle", "不支持的模型来源")
        fields.append("manifest_sha256")
        if "choice_sha256" in data:
            fields.append("choice_sha256")
    item = {name: data[name] for name in fields}
    dataset = re.fullmatch(r"([a-z0-9][a-z0-9_-]{0,63})@[a-f0-9]+", item["dataset"])
    stage, task, geometry = (
        ("mask-eval", "segment", "visible_board_mask_union")
        if role == "board"
        else ("obb-eval", "obb", "convex_quad_crop_pixels_v1")
    )
    suffix = r"/[0-9]{8}-[0-9]{6}-[a-f0-9]{4}"
    check(
        dataset
        and re.fullmatch(dataset[1] + "/train" + suffix, item["model"])
        and re.fullmatch(dataset[1] + "/" + stage + suffix, item["calibration"])
        and item["calibration"] == item["thresholds_from"]
        and item["part"] == "val"
        and item["task"] == task
        and item["geometry"] == geometry
        and item["simulated"] is False
        and item["half"] is False
        and item["operator"] == ">="
        and _number(item["threshold"], hi=1) > 0
        and (role != "board" or item["threshold"] < 1)
        and _count(item["imgsz"]) > 0
        and all(re.fullmatch(r"\w[\w.+-]{0,127}", item[k]) for k in ("arch", "predictor"))
        and all(
            re.fullmatch(r"fp1:sha256:[a-f0-9]{64}", item[k]) for k in ("dataset_fp", "split_fp")
        )
        and all(DIGEST.fullmatch(item[k]) for k in fields if k.endswith("_sha256")),
        "检测器训练与验证来源、参数或摘要不一致",
    )
    if "classes" in data:
        check(data["classes"] == [role], "模型类别冲突")
    params = data["params"]
    check(params["device"] == device and params["imgsz"] == item["imgsz"], "模型推理参数冲突")
    item["params"] = {"device": device, "imgsz": item["imgsz"]}
    if "hflip" in params:
        check(
            role == "board" and params["hflip"] is True and "conf" not in params, "镜像推理参数无效"
        )
        item["params"]["hflip"] = True
    if "conf" in params:
        check(
            _number(params["conf"]) < item["threshold"]
            and _number(params["iou"], hi=1) > 0
            and _count(params["max_det"]) > 0
            and _count(params["batch"]) == 1
            and params["rect"] is True,
            "推理前筛参数无效",
        )
        item["params"].update({k: params[k] for k in ("conf", "iou", "max_det", "batch", "rect")})
    return item


def _gallery(data, device):
    if data is None:
        return None
    _flag(data["enabled"])
    if not data["enabled"]:
        return {"enabled": False}
    item = {
        k: data[k]
        for k in [
            "enabled",
            "model",
            "gallery_sha256",
            "weights_sha256",
            "revision",
            "references",
            "brands",
            "threshold",
            "margin",
            "batch",
            "calibrated",
            "exclusions_sha256",
            "device",
        ]
    }
    _flag(item["calibrated"])
    check(
        item["model"] == "dinov2-small"
        and item["device"] == device
        and re.fullmatch(r"[a-f0-9]{40}", item["revision"])
        and all(DIGEST.fullmatch(item[k]) for k in item if k.endswith("_sha256"))
        and _count(item["batch"]) > 0
        and 0 < _count(item["brands"]) <= _count(item["references"])
        and (
            (item["threshold"] is None and item["margin"] is None)
            or (
                _number(item["threshold"], lo=-1, hi=1) >= -1 and _number(item["margin"], hi=2) >= 0
            )
        ),
        "品牌图库来源或阈值无效",
    )
    if "suggestion" in data:
        policy = data["suggestion"]
        check(
            item["threshold"] is None
            and type(policy) is dict
            and set(policy) == {"min_score", "min_margin", "chroma_floor"},
            "提示过滤参数无效或与自动归属混用",
        )
        item["suggestion"] = {k: _number(v, hi=1) for k, v in policy.items()}
    return item


def model_record(data):
    # 老任务只保存了模型名列表，不能据此认定版本、校准过程或运行设备。
    if data is None or type(data) is list:
        data = {}
    check(type(data) is dict, "模型快照无效")
    device = _device(data["device"]) if data.get("device") is not None else None
    models = {k: _detector(data.get(k), k, device) for k in ("board", "logo")}
    models.update(device=device, brand=_gallery(data.get("brand"), device))
    check(
        not (models["board"] or models["logo"] or (models["brand"] or {}).get("enabled"))
        or device is not None,
        "模型缺少指定设备",
    )
    return models


def _vote_summary(value):
    """仅导出选模表和三个成员的摘要，不复制模型路径和配置。"""
    check(
        type(value) is dict
        and set(value) == {"choice_sha256", "members"}
        and DIGEST.fullmatch(value["choice_sha256"]),
        "补检选模表摘要无效",
    )
    members = value["members"]
    check(type(members) is list and len(members) == 3, "补检模型数量无效")
    for entry in members:
        check(
            type(entry) is dict
            and set(entry) == {"seed", "weights_sha256", "calibration_sha256"}
            and type(entry["seed"]) is int
            and DIGEST.fullmatch(entry["weights_sha256"])
            and DIGEST.fullmatch(entry["calibration_sha256"]),
            "补检模型摘要无效",
        )
    check(
        {m["seed"] for m in members} == {42, 137, 2026}
        and len({m["weights_sha256"] for m in members}) == 3
        and len({m["calibration_sha256"] for m in members}) == 3,
        "补检成员不得重复",
    )
    return value


def graphic_policy(params):
    check(
        type(params) is dict
        and set(params) - {"shapes", "min_edge_balance", "min_silhouette"}
        == {"min_similarity", "min_margin", "max_chroma", "max_anchors"}
        and _number(params["min_similarity"], hi=1) > 0
        and _number(params["min_margin"], hi=1) > 0
        and _number(params["max_chroma"], hi=1) >= 0
        and 1 <= _count(params["max_anchors"]) <= 256,
        "图形匹配参数无效",
    )
    if "shapes" in params:
        shape_anchors(params["shapes"])
    if "min_silhouette" in params:
        check(
            any("silhouette" in row for row in params.get("shapes", [])),
            "轮廓匹配至少需要一个轮廓模板",
        )
    for key in ("min_edge_balance", "min_silhouette"):
        if key in params:
            check(_number(params[key], hi=1) > 0, "图形筛选阈值无效")
    return params


def _silhouette(code):
    check(type(code) is str and re.fullmatch("[0-9a-f]{128}", code), "轮廓指纹无效")
    return int(code, 16)


def shape_anchors(shapes):
    check(type(shapes) is list and 1 <= len(shapes) <= 64, "图形模板数量无效")
    anchors = []
    seen = set()
    for i, row in enumerate(shapes):
        check(
            type(row) is dict
            and set(row) - {"silhouette"} == {"brand_id", "code"}
            and isinstance(row["brand_id"], str)
            and row["brand_id"].strip(),
            "模板品牌无效",
        )
        signature = _signature(row["code"])
        if "silhouette" in row:
            check(0 < _silhouette(row["silhouette"]).bit_count() < 512, "模板轮廓无效")
        check(signature not in seen, "模板指纹重复")
        seen.add(signature)
        anchors.append((f"shape:{i}", row["brand_id"], signature))
    return anchors


def _signature(code):
    check(type(code) is str and re.fullmatch("[0-9a-f]{126}", code), "图形指纹无效")
    return int(code[:60], 16), int(code[60:120], 16), bytes.fromhex(code[120:])


def graphic_anchors(frames, limit):
    found = []
    for f in frames:
        for logo in f["logos"]:
            m = logo.get("match") or {}
            if "graphic_anchor" in m:
                check("text_hint" in m and isinstance(m["text_hint"], dict), "图形来源缺少文字")
                found.append(
                    (logo["id"], m["text_hint"].get("brand_id"), _signature(m["graphic_anchor"]))
                )
    if len(found) <= limit:
        return found
    return [found[i * len(found) // limit] for i in range(limit)]


def _clear_probe(probe, policy):
    check(type(probe) is dict and set(probe) == {"dx", "dy", "silhouette"}, "图形形状证据无效")
    dx, dy = (_count(probe[k]) for k in ("dx", "dy"))
    check(max(dx, dy) <= 64 * 32 * 3 * 255**2, "边缘能量超出范围")
    if probe["silhouette"] is not None:
        _silhouette(probe["silhouette"])
    # Horizontal camera motion flattens left-to-right transitions more than vertical ones.
    return max(dx, dy) > 0 and dx >= policy.get("min_edge_balance", 0) * dy


def _silhouette_choice(codes, probe, policy):
    if "min_silhouette" not in policy or not probe or not probe["silhouette"]:
        return None
    query = _silhouette(probe["silhouette"])
    best = {}
    for index, row in enumerate(policy["shapes"]):
        if "silhouette" not in row:
            continue
        target = _silhouette(row["silhouette"])
        score = 2 * (query & target).bit_count() / (query.bit_count() + target.bit_count())
        brand = row["brand_id"]
        if brand not in best or score > best[brand][0]:
            best[brand] = (score, f"shape:{index}")
    return _rank_graphics(best, codes, policy["min_silhouette"], policy["min_margin"])


def graphic_choice(codes, anchors, policy, probe=None):
    """Recompute the nearest distinct brands from the recorded binary descriptors."""
    if probe is not None and not _clear_probe(probe, policy):
        return None
    dynamic = _graphic_choice(codes, anchors, policy)
    if "shapes" not in policy:
        return dynamic
    static = _graphic_choice(codes, shape_anchors(policy["shapes"]), policy)
    silhouette = _silhouette_choice(codes, probe, policy)
    if len({h["brand_id"] for h in (dynamic, static, silhouette) if h}) > 1:
        return None
    return dynamic or static or silhouette


def _graphic_choice(codes, anchors, policy):
    check(type(codes) is list and len(codes) == 8, "图形视图缺失")
    views = [_signature(code) for code in codes]
    rgb = views[0][2]
    best = {}
    for source, brand, (light, edges, color) in anchors:
        delta = [a - b for a, b in zip(rgb, color, strict=True)]
        if max(abs(v - sum(delta) / 3) for v in delta) > 255 * policy["max_chroma"]:
            continue
        penalty = 0.1 * max(map(abs, delta)) / 255
        score = max(
            1 - (0.55 * (light ^ a).bit_count() + 0.35 * (edges ^ b).bit_count()) / 240 - penalty
            for a, b, _ in views
        )
        if brand not in best or score > best[brand][0]:
            best[brand] = (score, source)
    return _rank_graphics(best, codes, policy["min_similarity"], policy["min_margin"])


def _rank_graphics(best, codes, minimum, min_margin):
    if not best:
        return None
    ranked = sorted(best, key=lambda k: best[k][0], reverse=True)
    brand = ranked[0]
    score, source = best[brand]
    margin = score - (best[ranked[1]][0] if len(ranked) > 1 else 0)
    if score < minimum or margin < min_margin:
        return None
    return dict(
        brand_id=brand,
        source_id=source,
        similarity=round(score, 6),
        margin=round(margin, 6),
        views=codes,
    )


def text_lexicon(params):
    """Reject ambiguous normalized aliases before reading any frame."""
    check(
        type(params) is dict
        and set(params) - {"graphics", "exclude_words"}
        == {"aliases", "gallery_sha256", "sha256", "min_exact", "min_length"}
        and all(
            isinstance(params[k], str) and DIGEST.fullmatch(params[k])
            for k in ("sha256", "gallery_sha256")
        )
        and _number(params["min_exact"], hi=1) > 0
        and 3 <= _count(params["min_length"]) <= 64
        and type(params["aliases"]) is dict
        and 0 < len(params["aliases"]) <= 512,
        "跨场文字参数无效",
    )
    if "graphics" in params:
        graphic_policy(params["graphics"])
        check(
            all(s["brand_id"] in params["aliases"] for s in params["graphics"].get("shapes", [])),
            "模板品牌不在图库中",
        )
    result = {}
    for brand, aliases in params["aliases"].items():
        check(type(aliases) is list and len(aliases) <= 32, "品牌别名列表无效")
        for value in [brand, *aliases]:
            check(
                isinstance(value, str) and value.isprintable() and 0 < len(value.strip()) <= 96,
                "品牌文字无效",
            )
            key = "".join(c for c in value.lower().replace("+", "plus") if c.isalnum())
            if len(key) >= params["min_length"]:
                check(result.setdefault(key, brand) == brand, "归一化品牌别名冲突")
    check(result, "没有可用的文字品牌")
    if "exclude_words" in params:
        excluded = params["exclude_words"]
        check(
            type(excluded) is list
            and 1 <= len(excluded) <= 64
            and all(
                isinstance(w, str)
                and w.isalnum()
                and w == w.lower()
                and 3 <= len(w) <= 64
                and w not in result
                for w in excluded
            )
            and len(set(excluded)) == len(excluded),
            "排除词无效或与品牌重叠",
        )
    return result


def check_vote_config(config, summary):
    locator = config.get("board_logos", {})
    if locator.get("match_marks") or "template_sha256" in summary:
        check(
            locator.get("match_marks") is True
            and locator.get("marks_sha256") == summary.get("template_sha256"),
            "本场模板摘要与任务配置不符",
        )
    check(
        config.get("board_logos", {}).get("detail_recheck", False)
        is summary.get("detail_recheck", False),
        "细节补检配置不符",
    )
    check(config.get("cross_gallery") == summary.get("cross_gallery"), "跨场文字配置不符")
    check(config.get("ocr") == summary.get("ocr"), "OCR 配置不符")
    check(config.get("temporal") == summary.get("temporal"), "跨帧配置不符")
    check(
        config.get("board_logos", {}).get("scoreboard") == summary.get("scoreboard"),
        "比分条布局与任务配置不一致",
    )
    if "vote_review" not in config and "vote_review" not in summary:
        return
    pinned = config["vote_review"]
    public = {
        "choice_sha256": pinned["choice_sha256"],
        "members": [
            {
                "seed": m["seed"],
                "weights_sha256": m["board"]["weights_sha256"],
                "calibration_sha256": m["board"]["calibration_sha256"],
            }
            for m in pinned["members"]
        ],
    }
    check(digest(public) == digest(summary.get("vote_review")), "补检配置与运行摘要不符")


def summary_record(data):
    """限定实际媒体测量与分析范围。不会复制任意媒体位置、图库条目或额外参数。"""
    raw = data["media"]
    media = {
        "kind": raw["kind"],
        **_selected(raw, _MEDIA_INTS, _count),
        **_selected(raw, _MEDIA_FLAGS, _flag),
        **_selected(raw, ("nominal_fps", "sample_fps"), _number),
    }
    for name, choices in (
        ("time_base", ("none", "opencv_pos_msec", "arrival_monotonic", "pts", "synthetic")),
        (
            "stop_reason",
            ("image", "eof", "duration_limit", "frame_limit", "operator_stop", "disconnected"),
        ),
    ):
        if name in raw:
            check(raw[name] in choices, "不支持的时间或停止记录")
            media[name] = raw[name]
    devices = data.get("runtime_devices") or {}
    stages = data["stages"]
    check(type(stages) is dict, "阶段记录无效")
    stage_keys = ("media", "model", "board", "logo", "brand", "quality", "tracks", "exposure")
    result = {
        "media": media,
        **{k: data.get(k) for k in ("source_sha256", "frames_sha256", "limitations")},
        "stages": {k: stages[k] for k in stage_keys if k in stages},
        **_selected(data, _SUMMARY_FLAGS, _flag),
        **_selected(data, _SUMMARY_INTS, _count),
        "runtime_devices": _selected(devices, _ROLES, _device),
    }
    if stages.get("brand") == "commercial-template-v1":
        sha = data.get("template_sha256") or data.get("brand_evidence", {}).get("gallery_sha256")
        check(isinstance(sha, str) and DIGEST.fullmatch(sha), "缺少本场模板摘要")
        result["template_sha256"] = sha
    if "vote_review" in data:
        result["vote_review"] = _vote_summary(data["vote_review"])
    if "detail_recheck" in data:
        check("vote_review" in data and data["detail_recheck"] is True, "细节补检缺少投票来源")
        result["detail_recheck"] = True
    if "cross_gallery" in data:
        text_lexicon(data["cross_gallery"])
        check("ocr" not in data and "temporal" not in data, "跨场拒识不允许叠加其他提示")
        result["cross_gallery"] = data["cross_gallery"]
    if "ocr" in data:
        params = data["ocr"]
        numeric = {"min_exact", "min_repeat", "min_visual", "min_correlation"}
        check(
            type(params) is dict
            and set(params) == numeric | {"sha256", "offsets", "max_ms", "max_candidates"}
            and DIGEST.fullmatch(params["sha256"])
            and all(_number(params[k], hi=1) > 0 for k in numeric)
            and params["min_repeat"] <= params["min_exact"]
            and 0 < _count(params["max_ms"]) <= 1000
            and 0 < _count(params["max_candidates"]) <= 4096
            and type(params["offsets"]) is list
            and 1 <= len(params["offsets"]) <= 6
            and all(0 < _count(v) <= 24 for v in params["offsets"])
            and params["offsets"] == sorted(set(params["offsets"])),
            "OCR 参数无效",
        )
        result["ocr"] = params
        result["ocr_stats"] = _selected(
            data["ocr_stats"], ("candidates", "reads", "additional", "hints", "skipped"), _count
        )
    if "temporal" in data:
        params = data["temporal"]
        numeric = {
            "min_score",
            "anchor_margin",
            "stable_score",
            "stable_margin",
            "stable_anchor",
            "near_duplicate",
            "similarity",
            "color_distance",
            "ref_floor",
            "query_floor",
            "color_cosine",
        }
        check(
            type(params) is dict
            and set(params) == numeric | {"window_ms", "capacity"}
            and type(params["window_ms"]) is int
            and 0 < params["window_ms"] <= 60000
            and type(params["capacity"]) is int
            and 0 < params["capacity"] <= 4096
            and all(_number(params[k], hi=1) >= 0 for k in numeric),
            "跨帧配置无效",
        )
        result["temporal"] = params
    if "scoreboard" in data:
        params = data["scoreboard"]
        check(
            type(params) is dict
            and set(params) - {"before_inference"} == {"columns", "top", "bottom", "contrast"}
            and type(params.get("before_inference", False)) is bool
            and type(params["columns"]) is list
            and len(params["columns"]) == 5
            and all(_number(a, hi=1) < _number(b, hi=1) for a, b in pairwise(params["columns"]))
            and _number(params["top"], hi=1) < _number(params["bottom"], hi=1)
            and _number(params["contrast"], hi=1) > 0,
            "比分条布局无效",
        )
        result["scoreboard"] = params
    check(
        result["source_sha256"] is None or DIGEST.fullmatch(result["source_sha256"]), "来源摘要无效"
    )
    check(
        all(re.fullmatch(r"[\w][\w.+-]{0,127}", value) for value in result["stages"].values()),
        "阶段名无效",
    )
    return result


def sampling_record(data, media):
    if media["kind"] == "image":
        return {}
    options = data or {}
    record = _selected(options, ("sample_fps",), _number)
    record.update(_selected(options, ("max_duration_ms", "max_gap_ms"), _count))
    if "sample_fps" in record:
        check(
            record["sample_fps"] > 0
            and media.get("sample_fps", record["sample_fps"]) == record["sample_fps"],
            "任务与实际抽样率不一致",
        )
    return record


def attribution(facts):
    """只按本地文件内容摘要选择记录。标题、路径、外部服务或调用方声明不参与选择。"""
    summary = facts["summary"]
    if facts["job"]["source_kind"] not in ("file", "video") or summary["media"]["kind"] != "file":
        return None
    title = _CLIPS.get(summary["source_sha256"])
    if not title:
        return None
    changes = ["按时间采样并计算广告栏可见区域"]
    for key, note in zip(
        IMAGES, ("帧画面转为 JPEG", "叠加分析标注", "生成可见区域掩膜"), strict=True
    ):
        if any(r[key] for r in facts["frames"]):
            changes.append(note)
    return {
        "source": "Wikimedia Commons",
        "file": title,
        "agency": "Mehr News Agency",
        "author": "Mehdi Mortazavian (uncredited)",
        "license": "CC BY 4.0",
        "changes": "，".join(changes) + "。未附原始录像。",
    }


def _assessment_state(facts):
    summary, models, report = facts["summary"], facts["models"], facts["report"]
    stages, gallery = summary["stages"], models["brand"]
    no_logo = stages.get("logo") == "no_model" or stages.get("brand") == "no_logo_model"
    no_gallery = stages.get("brand") == "no_gallery" or (gallery and not gallery["enabled"])
    if stages.get("brand") == "commercial-template-v1":
        check(
            gallery == {"enabled": False}
            and models["board"]
            and models["logo"]
            and stages.get("logo") == "board-logos"
            and summary["media"]["kind"] == "file"
            and summary.get("calibrated") is False
            and summary.get("template_sha256")
            and "vote_review" not in summary,
            "本场模板试算来源冲突",
        )
        seen = set()
        for frame in facts["frames"]:
            by_id = {logo["id"]: logo for logo in frame.get("logos", ())}
            for logo in frame.get("logos", ()):
                brand = logo.get("brand_id")
                if "template_anchor" in logo:
                    anchor = by_id.get(logo["template_anchor"])
                    check(
                        anchor
                        and anchor is not logo
                        and not anchor.get("template_anchor")
                        and brand
                        and anchor.get("brand_id") == brand
                        and 0.82 <= logo["match"]["score"] <= anchor["match"]["score"],
                        "同屏模板参考与品牌证据不符",
                    )
                if brand is None:
                    continue
                match = logo.get("match") or {}
                record = report["evidence"].get(logo["id"], {})
                check(
                    brand
                    == logo.get("template_hint")
                    == match.get("brand_id")
                    == record.get("brand_id")
                    and match.get("reason") == "matched"
                    and match.get("score") == record.get("score")
                    and not logo.get("reasons")
                    and not logo.get("review_reason"),
                    "本场品牌与标志证据不符",
                )
                seen.add(logo["id"])
        check(
            seen == {k for k, v in report["evidence"].items() if v["brand_id"] is not None},
            "自动归属缺少本场模板证据",
        )
        return "template"
    if no_logo:
        check(
            not models["logo"]
            and not report["evidence"]
            and not any(f.get("logos") for f in facts["frames"]),
            "未加载标志检测器却有标志记录",
        )
    if gallery and gallery["enabled"]:
        check(not no_logo and not no_gallery, "图库与任务阶段冲突")
    if not facts["time_applicable"]:
        return "image"
    if no_logo:
        return "no_logo_model"
    if no_gallery or (gallery and (gallery["threshold"] is None or gallery["brands"] < 2)):
        check(
            not any(c["brand_id"] is not None for c in report["evidence"].values()),
            "无有效图库却存在自动归属品牌",
        )
        if report["brands"] and report["reviews"]:
            return "manual"
        if no_gallery:
            return "no_gallery"
        return "single_brand" if gallery["brands"] < 2 else "no_thresholds"
    if (
        gallery
        and gallery["enabled"]
        and stages.get("brand") == "brand-dino"
        and stages.get("logo") == "board-logos"
    ):
        return "evaluated"
    return (
        "recorded"
        if report["brands"] or any(c["brand_id"] is not None for c in report["evidence"].values())
        else "not_recorded"
    )


def assessment(facts):
    report = facts["report"]
    status = _assessment_state(facts)
    assessed = status in ("evaluated", "recorded", "manual", "template")
    return {
        "status": status,
        "note": _STATUS[status],
        "observed_ms": report["observed_ms"] if facts["time_applicable"] else None,
        "board_visible_ms": report["board_visible_ms"] if facts["time_applicable"] else None,
        "known_ms": report["known_ms"] if assessed else None,
        "unknown_ms": report["unknown_ms"] if assessed and status != "manual" else None,
        "brand_count": len(report["brands"]) if assessed else None,
    }


def provenance_csv(facts):
    """单独核验的字段表只处理受限类型和固定字段名，不混入自由文本。"""
    table = StringIO(newline="")
    writer = csv.writer(table, quoting=csv.QUOTE_ALL)
    writer.writerow(["section", "field", "value"])

    def write(section, items):
        for key, value in sorted(items.items()):
            if type(value) is dict:
                write(section + "." + key, value)
            elif section == "summary.vote_review" and key == "members":
                for index, member in enumerate(value):
                    write(f"{section}.members.{index}", member)
            else:
                writer.writerow([section, key, value])

    summary = facts["summary"]
    write("assessment", facts["assessment"])
    write(
        "rules",
        {
            key: facts["report"]["rules"][key]
            for key in ("min_score", "min_area_ratio", "min_clarity", "min_duration_ms")
        },
    )
    write("models", facts["models"])
    write("sampling", facts["sampling"])
    write("summary", {k: v for k, v in summary.items() if k not in ("limitations", "stages")})
    write("attribution", facts["attribution"] or {"source": None})
    return "\ufeff" + table.getvalue()


def _check_coverage(facts):
    summary, rows = facts["summary"], facts["frames"]
    media = summary["media"]
    kind = media["kind"]
    check(
        kind in ("file", "stream", "image") and facts["time_applicable"] is (kind != "image"),
        "媒体类型与时轴冲突",
    )
    check(
        rows
        and (kind != "image" or len(rows) == 1)
        and media.get("sampled_frames", len(rows)) == len(rows),
        "抽样帧数冲突",
    )
    check(media.get("decoded_frames", len(rows)) >= len(rows), "抽样数超过解码数")
    total = visible = previous = 0
    for row in rows:
        start, end = _count(row["start_ms"]), _count(row["end_ms"])
        pixels = _count(row["board_pixels"])
        check(
            (start == end == 0 if kind == "image" else previous <= start < end)
            and pixels <= _count(row["width"]) * _count(row["height"]),
            "抽样时间或栏面面积不一致",
        )
        previous = end
        total += end - start
        if pixels:
            visible += end - start
    report = facts["report"]
    check(
        _count(report["observed_ms"]) == total and _count(report["board_visible_ms"]) == visible,
        "观察时长或广告栏时长与证据帧不符",
    )
    for key in ("min_score", "min_area_ratio", "min_clarity"):
        _number(report["rules"][key], hi=1)
    _count(report["rules"]["min_duration_ms"])
    if media.get("declared_mismatch") is not None:
        check(
            (media["declared_frames"] != media["decoded_frames"]) == media["declared_mismatch"],
            "帧数差异与记录不符",
        )
    missing = sum(not all(r[k] for k in IMAGES) for r in rows)
    for key, value in (
        ("board_visible_frames", sum(r["board_pixels"] > 0 for r in rows)),
        ("estimated_end_frames", sum(r["end_estimated"] for r in rows)),
        ("missing_evidence_frames", missing),
        ("evidence_complete", missing == 0),
    ):
        if key in summary:
            check(summary[key] == value, "完整性记录与证据帧不符")
    if summary.get("coverage_complete") and "stop_reason" in media:
        check(
            kind == "file"
            and media["stop_reason"] == "eof"
            and not any(
                media.get(k)
                for k in (
                    "duration_limited",
                    "declared_mismatch",
                    "clock_estimated",
                    "gaps",
                    "gap_ms",
                    "disconnects",
                    "dropped_tails",
                )
            )
            and not (summary.get("gaps") or summary.get("gap_ms"))
            and not any(r["gap_before_ms"] for r in rows)
            and all(a["end_ms"] == b["start_ms"] for a, b in pairwise(rows)),
            "完整覆盖与时间轴冲突",
        )
    if "evidence_bytes" in summary and "max_evidence_bytes" in summary:
        check(summary["evidence_bytes"] <= summary["max_evidence_bytes"], "证据图超出预算")


def _check_vote_frames(facts):
    """补检项在原始帧、候选证据和计时记录中必须保持同一身份。"""
    vote = facts["summary"].get("vote_review")
    report = facts["report"]
    if vote is not None:
        models = facts["models"]
        check(
            facts["schema"] == V2
            and models["board"]
            and models["logo"]
            and (models["brand"] or {}).get("enabled")
            and all(
                models["board"][k] == vote["members"][0][k]
                for k in ("weights_sha256", "calibration_sha256")
            ),
            "补检来源与主模型不一致",
        )
    extras = set()
    for frame in facts["frames"]:
        check(("vote_review" in frame) == (vote is not None), "帧补检记录与任务不一致")
        if vote is None:
            for logo in frame.get("logos", ()):
                check(
                    logo.get("review_reason") != "board_vote"
                    and "vote_coverage" not in logo
                    and (logo.get("match") or {}).get("reason") != "vote_review",
                    "补检候选缺少来源",
                )
            continue
        counts = frame["vote_review"]
        check(
            type(counts) is dict
            and set(counts)
            == {"primary_tiles", "primary_logos", "added", "skipped_tiles", "ignored_components"}
            and all(type(n) is int and n >= 0 for n in counts.values()),
            "补检计数无效",
        )
        tiles, logos = frame["tiles"], frame["logos"]
        boundary = counts["primary_tiles"]
        check(
            boundary <= len(tiles)
            and counts["primary_logos"] + counts["added"] == len(logos)
            and counts["skipped_tiles"] <= frame["skipped_tiles"]
            and counts["ignored_components"] <= frame["ignored_components"]
            and (frame["board_pixels"] or (not any(counts.values()) and not tiles)),
            "补检计数与原帧不符",
        )
        for index, logo in enumerate(logos):
            added = index >= counts["primary_logos"]
            tile = _count(logo["tile_index"])
            match = logo.get("match") or {}
            check(
                tile < len(tiles)
                and (tile >= boundary) == added
                and (logo.get("review_reason") == "board_vote") == added
                and (match.get("reason") == "vote_review") == added
                and ("vote_coverage" in logo) == added,
                "补检索引或候选来源冲突",
            )
            if not added:
                continue
            ref = f"frame:{frame['frame_index']}"
            cid = f"{ref}:logo:{index}"
            check(
                logo["id"] == cid
                and logo["brand_id"] is None
                and match["brand_id"] is None
                and logo["reasons"] == []
                and logo.get("duplicate_of") is None
                and _number(logo["vote_coverage"], hi=1) > 0
                and _number(logo["coverage"], hi=1) == logo["quality"]["coverage"]
                and logo["coverage"] <= logo["vote_coverage"] + 1e-6,
                "补检候选必须保持未确认",
            )
            if facts["summary"]["media"]["kind"] != "image":
                evidence = report["evidence"][cid]
                check(
                    evidence["brand_id"] is None and evidence["evidence_ref"] == ref,
                    "补检原始证据不得归属品牌",
                )
            extras.add(cid)
    if not extras:
        return
    if facts["summary"]["media"]["kind"] != "image":
        observed = set()
        for observation in facts["observations"]:
            for candidate in observation["candidates"]:
                cid = candidate["id"]
                if cid in extras:
                    check(
                        cid not in observed
                        and candidate["brand_id"] is None
                        and candidate["evidence_ref"] == report["evidence"][cid]["evidence_ref"],
                        "补检原始观察与证据冲突",
                    )
                    observed.add(cid)
        check(extras == observed, "补检候选缺少原始观察")
    reviews = {}
    for edit in report["reviews"]:
        cid = edit["candidate_id"]
        if cid in extras and not edit["exclude"] and edit["after"]["status"] == "candidate":
            reviews.setdefault(cid, []).append(edit)
    for brand in report["brands"]:
        for interval in brand["intervals"]:
            for part in interval["segments"]:
                for cid in extras.intersection([part["candidate_id"], *part["candidate_ids"]]):
                    check(
                        any(
                            edit["brand_id"] == brand["brand_id"] == edit["after"]["brand_id"]
                            and edit["start_ms"]
                            <= part["start_ms"]
                            < part["end_ms"]
                            <= edit["end_ms"]
                            and edit["operator"].strip()
                            and edit["reason"].strip()
                            for edit in reviews.get(cid, ())
                        ),
                        "计入曝光的补检候选缺少对应复核",
                    )


def _check_ocr(frames, summary, policy):
    params = summary.get("ocr")
    count = 0
    for f in frames:
        for logo in f.get("logos", ()):
            m = logo.get("match") or {}
            if "ocr" not in m:
                continue
            count += 1
            hint = m["ocr"]
            check(
                params
                and policy
                and m.get("withheld") in ("low_score", "low_margin")
                and not m.get("temporal")
                and m["score"] >= params["min_visual"]
                and m["margin"] > 0
                and type(hint) is dict
                and set(hint) == {"brand_id", "word", "evidence"},
                "文字提示不允许自动归属或叠加",
            )
            key = "".join(c for c in hint["brand_id"].lower().replace("+", "plus") if c.isalnum())
            word = hint["word"]
            votes = hint["evidence"]
            check(
                len(key) >= 4
                and type(word) is str
                and (
                    word == key
                    or (
                        len(key) >= 6
                        and len(key) == len(word)
                        and sum(a != b for a, b in zip(key, word, strict=True)) == 1
                    )
                )
                and type(votes) is list
                and len(votes) in (1, 2)
                and len({v["frame_index"] for v in votes}) == len(votes),
                "文字证据不符",
            )
            for v in votes:
                offset = _count(v["frame_index"]) - f["frame_index"]
                dt = _count(v["source_ms"]) - f["source_ms"]
                check(
                    set(v) == {"frame_index", "source_ms", "score", "correlation"}
                    and _number(v["correlation"], hi=1) >= params["min_correlation"]
                    and (
                        (
                            abs(offset) in params["offsets"]
                            and offset * dt > 0
                            and abs(dt) <= params["max_ms"]
                        )
                        or (offset == 0 and abs(dt) <= 1)
                    )
                    and _number(v["score"], hi=1) >= params["min_repeat"]
                    and (
                        len(votes) == 2
                        or (not offset and word == key and v["score"] >= params["min_exact"])
                    ),
                    "文字支持帧不符",
                )
    if params:
        stats = summary["ocr_stats"]
        check(
            count == stats["hints"] <= stats["candidates"] <= params["max_candidates"]
            and stats["additional"] <= stats["reads"],
            "文字提示统计不符",
        )


def _check_temporal(frames, summary, policy):
    params = summary.get("temporal")
    layout = summary.get("scoreboard", {})
    anchors = {}
    pending = []
    segment = 0
    previous = None
    last = -1
    for f in frames:
        if "masked_scoreboard" in f:
            check(
                layout.get("before_inference")
                and f["masked_scoreboard"]
                == [
                    round(layout["columns"][0] * f["width"]),
                    round(layout["top"] * f["height"]),
                    round(layout["columns"][-1] * f["width"]),
                    round(layout["bottom"] * f["height"]),
                ],
                "遮挡范围与比分条布局不符",
            )
        current = (f.get("cut_id"), f.get("width"), f.get("height"))
        ms = f.get("start_ms", 0)
        if previous != current or f.get("gap_before_ms") or ms <= last:
            segment += 1
        previous, last = current, ms
        for logo in f.get("logos", ()):
            m = logo.get("match") or {}
            if params and m.get("best_id") and "withheld" not in m and "temporal" not in m:
                anchors[logo["id"]] = (segment, ms, m)
            if "temporal" in m:
                pending.append((segment, ms, m))
    for section, ms, m in pending:
        hint = m["temporal"]
        check(
            params
            and policy
            and type(hint) is dict
            and set(hint) == {"brand_id", "source_id", "similarity", "color_distance"}
            and m.get("withheld") in ("low_score", "low_margin")
            and m["score"] >= params["min_score"]
            and m["margin"] > 0
            and _number(hint["similarity"], hi=1) >= params["similarity"]
            and _number(hint["color_distance"]) <= params["color_distance"]
            and type(hint["source_id"]) is str
            and hint["source_id"] in anchors,
            "跨帧提示无效",
        )
        origin, time, anchor = anchors[hint["source_id"]]
        check(
            section == origin
            and 0 < abs(ms - time) <= params["window_ms"]
            and hint["brand_id"] == anchor["best_id"]
            and (
                anchor["margin"] >= params["anchor_margin"]
                or (
                    m["withheld"] == "low_margin"
                    and (
                        m["margin"] >= params["stable_margin"]
                        or hint["similarity"] >= params["near_duplicate"]
                        or (
                            m["score"] >= params["stable_score"]
                            and anchor["margin"] >= params["stable_anchor"]
                        )
                    )
                )
            ),
            "跨帧来源不符",
        )


def _check_trace(facts):
    if facts["schema"] == V1:
        check(
            not ({"models", "sampling", "assessment", "attribution"} & facts.keys()),
            "旧报告包含有新版记录",
        )
        return
    _safe(facts)
    summary, models, sampling = facts["summary"], facts["models"], facts["sampling"]
    for current, expected in (
        (summary, summary_record(summary)),
        (models, model_record(models)),
        (sampling, sampling_record(sampling, summary["media"])),
        (facts["attribution"], attribution(facts)),
        (facts["assessment"], assessment(facts)),
    ):
        check(digest(current) == digest(expected), "报告来源、抽样或评估结论发生变化")
    _check_coverage(facts)
    policy = (models.get("brand") or {}).get("suggestion")
    cross = summary.get("cross_gallery")
    lexicon = text_lexicon(cross) if cross else {}
    if cross:
        check(
            policy
            and cross["gallery_sha256"] == models["brand"]["gallery_sha256"]
            and len(cross["aliases"]) == models["brand"]["brands"],
            "跨场图库不符",
        )
    _check_ocr(facts["frames"], summary, policy)
    _check_temporal(facts["frames"], summary, policy)
    graphics = (cross or {}).get("graphics")
    anchors = graphic_anchors(facts["frames"], graphics["max_anchors"]) if graphics else []
    for frame in facts["frames"]:
        for logo in frame.get("logos", ()):
            match = logo.get("match") or {}
            if "scoreboard" in logo.get("reasons", ()):
                check(
                    "scoreboard" in summary
                    and not match
                    and logo.get("quality") is None
                    and logo.get("brand_id") is None
                    and logo["id"] not in facts["report"]["evidence"],
                    "比分条不得携带品牌或计入曝光",
                )
            if cross and match:
                check(
                    match.get("withheld") and "ocr" not in match and "temporal" not in match,
                    "跨场模式不得保留未核实的视觉提示",
                )
            if "graphic_anchor" in match:
                check(graphics and "text_hint" in match, "缺少图形参考配置")
            if "excluded_text" in match:
                blocked = match["excluded_text"]
                check(
                    cross
                    and type(blocked) is dict
                    and set(blocked) == {"word", "score"}
                    and blocked["word"] in cross.get("exclude_words", [])
                    and _number(blocked["score"], hi=1) >= cross["min_exact"]
                    and not {"text_hint", "graphic_hint", "graphic_anchor"}.intersection(match),
                    "排除词与品牌提示冲突",
                )
            probe = match.get("graphic_probe")
            guarded = graphics and ("min_edge_balance" in graphics or "min_silhouette" in graphics)
            if "graphic_probe" in match:
                check(
                    guarded
                    and not {"text_hint", "excluded_text", "graphic_anchor"}.intersection(match),
                    "图形形状来源冲突",
                )
                _clear_probe(probe, graphics)
            if "graphic_hint" in match:
                graphic = match["graphic_hint"]
                check(
                    graphics
                    and "text_hint" not in match
                    and type(graphic) is dict
                    and graphic.get("source_id") != logo["id"]
                    and (not guarded or probe is not None)
                    and graphic_choice(graphic.get("views"), anchors, graphics, probe) == graphic
                    and not (
                        "min_silhouette" in graphics
                        and graphic["source_id"].startswith("shape:")
                        and (logo.get("quality") or {}).get("insufficient_support")
                    ),
                    "图形提示与参考或可见支持不一致",
                )
            if "text_hint" in match:
                hint = match["text_hint"]
                check(
                    cross
                    and type(hint) is dict
                    and set(hint) == {"brand_id", "word", "score", "view", "action"}
                    and isinstance(hint["word"], str)
                    and hint["word"] in lexicon
                    and lexicon[hint["word"]] == hint["brand_id"]
                    and _number(hint["score"], hi=1) >= cross["min_exact"]
                    and hint["view"] in ("original", "padded", "contrast")
                    and (
                        hint["action"] in ("agrees", "corrects")
                        if match.get("withheld") == "unverified_visual"
                        else hint["action"] == "adds"
                    ),
                    "独立文字证据无效",
                )
            if policy and match:
                check(
                    match.get("brand_id") is None and logo.get("brand_id") is None,
                    "过滤提示不得自动确认品牌",
                )
                score, margin = match.get("score"), match.get("margin")
                if score is None or score < policy["min_score"]:
                    check(match.get("withheld") == "low_score", "低相似度提示未拒识")
                elif margin is None or margin <= 0 or margin < policy["min_margin"]:
                    check(match.get("withheld") == "low_margin", "低分差提示未拒识")
            if "withheld" in match:
                check(
                    policy
                    and (
                        match["withheld"] in ("low_score", "low_margin", "color_conflict")
                        or (cross and match["withheld"] == "unverified_visual")
                    )
                    and all(
                        match.get(k) is None for k in ("best_id", "second_id", "reference_sha256")
                    ),
                    "拒识候选不得展示近邻品牌",
                )
    snapshot = (facts["acceptance"] or {}).get("snapshot", {})
    if "summary" in snapshot:
        check(
            digest(summary_record(snapshot["summary"])) == digest(summary), "抽样信息与签认记录不符"
        )
    if "config" in snapshot:
        config = snapshot["config"]
        check_vote_config(config, summary)
        check(
            digest(model_record(config.get("models"))) == digest(models)
            and digest(sampling_record(config.get("media"), summary["media"])) == digest(sampling),
            "模型或抽样配置与签认记录不符",
        )
    bound = snapshot.get("evidence", {})
    for key, raw in (
        ("config", snapshot.get("config")),
        ("summary", snapshot.get("summary")),
        ("stages", snapshot.get("summary", {}).get("stages", {})),
        ("models", snapshot.get("config", {}).get("models", {})),
        ("brand", snapshot.get("config", {}).get("brand", {})),
        ("rules", facts["report"]["rules"]),
        ("rates", facts["report"]["rates"]),
    ):
        if key + "_sha256" in bound:
            check(bound[key + "_sha256"] == digest(raw), "签认的配置或报告摘要不匹配")


def _show(value):
    if value is None:
        return "未记录"
    if type(value) is bool:
        return "是" if value else "否"
    return str(value)


def trace_lines(facts):
    summary, models = facts["summary"], facts["models"]
    media = summary["media"]
    actual = summary["runtime_devices"]
    if facts["time_applicable"]:
        ending = {
            "duration_limit": "到达时长上限",
            "frame_limit": "到达帧数或记录上限",
            "operator_stop": "人工结束直播",
            "disconnected": "直播断开",
            "eof": "读取至文件末尾",
        }.get(media.get("stop_reason"), "未记录")
        duration = facts["sampling"].get("max_duration_ms")
        limit = (
            "未设上限" if duration == 0 else ("未记录" if duration is None else f"{duration} 毫秒")
        )
        complete = False if media["kind"] == "stream" else summary.get("coverage_complete")
        rows = [
            f"目标采样率 {_show(media.get('sample_fps'))} 帧/秒　时长上限 {limit}　停止原因 {ending}",
            f"声明 {_show(media.get('declared_frames'))} 帧　解码 {_show(media.get('decoded_frames'))} 帧　采样 {len(facts['frames'])} 帧　声明与解码不符 {_show(media.get('declared_mismatch'))}",
            f"时间基准 {_show(media.get('time_base'))}　完整覆盖 {_show(complete)}　断档 {_show(summary.get('gaps', media.get('gaps')))} 次，共 {_show(summary.get('gap_ms', media.get('gap_ms')))} 毫秒",
        ]
    else:
        rows = ["单张图片没有采样率、播出时长或时间轴。"]
    rows.append(
        f"图片证据齐全 {_show(summary.get('evidence_complete'))}　缺图 {_show(summary.get('missing_evidence_frames'))} 帧　全流程已校准 {_show(summary.get('calibrated'))}"
    )
    rows.append(f"任务指定设备 {_show(models['device'])}　设备实测记录仅在任务实际提供时列出。")
    sections = [("抽样与完整性", rows)]
    for role, title in (("board", "栏面分割"), ("logo", "标志检测")):
        detector = models[role]
        if detector is None:
            disabled = role == "logo" and summary["stages"].get("logo") == "no_model"
            sections.append((title, ["未启用。" if disabled else "没有完整的模型与验证记录。"]))
            continue
        source = "本机验证记录" if detector["source"] == "validation" else "离线模型包"
        sections.append(
            (
                title,
                [
                    f"{source}　{detector['arch']}　输入 {detector['imgsz']}　判定 ≥ {detector['threshold']}　实际设备 {_show(actual.get(role))}",
                    f"训练版本　{detector['model']}",
                    f"阈值取自验证集　{detector['calibration']}",
                    f"权重 SHA-256　{detector['weights_sha256']}",
                ],
            )
        )
    brand = models["brand"]
    if brand and brand["enabled"]:
        rows = [
            f"dinov2-small　{brand['brands']} 个品牌　{brand['references']} 张参考图　实际设备 {_show(actual.get('brand'))}",
            f"相似度阈值 {_show(brand['threshold'])}　分差阈值 {_show(brand['margin'])}　品牌阈值已校准 {_show(brand['calibrated'])}",
            f"权重 SHA-256　{brand['weights_sha256']}",
            f"图库 SHA-256　{brand['gallery_sha256']}",
        ]
    elif "template_sha256" in summary:
        rows = [
            "本场商业模板与标志框联合识别，仅供试算。",
            f"图库 SHA-256　{summary['template_sha256']}",
        ]
    elif brand or summary["stages"].get("brand") in ("no_gallery", "no_logo_model"):
        rows = ["未启用。"]
    else:
        rows = ["没有完整的品牌检索记录。"]
    if facts["assessment"]["brand_count"] is not None:
        rules = facts["report"]["rules"]
        rows.append(
            f"曝光规则下限　得分 {rules['min_score']}　面积占比 {rules['min_area_ratio']}　清晰度 {rules['min_clarity']}　时长 {rules['min_duration_ms']} 毫秒"
        )
    sections.append(("品牌检索", rows))
    if "vote_review" in summary:
        added = sum(frame["vote_review"]["added"] for frame in facts["frames"])
        sections.append(
            (
                "三种子补检",
                [
                    f"追加候选 {added} 个，只有复核确认后才参与品牌计时。",
                    f"选模表 SHA-256　{summary['vote_review']['choice_sha256']}",
                ],
            )
        )
    credit = facts["attribution"]
    if credit:
        rows = [
            f"来源　{credit['source']}　许可　{credit['license']}",
            credit["file"],
            f"署名　{credit['agency']} / {credit['author']}",
            f"改动　{credit['changes']}",
        ]
    else:
        rows = ["未匹配本地录像许可记录。请另行核实来源、署名和再分发权限。"]
    sections.append(("素材来源与改动", rows))
    return sections


LABELS = {
    "observed_ms": "观察时长",
    "board_visible_ms": "广告栏可见时长",
    "known_ms": "确认品牌覆盖时长",
    "unknown_ms": "未知品牌覆盖时长",
    "brand_count": "确认品牌数",
}


def metrics(facts) -> list[tuple[str, str]]:
    assessment = facts["assessment"]
    if not facts["time_applicable"]:
        row = facts["frames"][0]
        return [
            ("图像尺寸", f"{row['width']} × {row['height']}"),
            ("栏面像素", str(row["board_pixels"])),
            ("栏面占比", f"{row['area_ratio']:.2%}"),
            ("曝光时长与估值", "不适用"),
        ]
    return [
        (
            LABELS[key],
            "未评估"
            if assessment[key] is None
            else str(assessment[key])
            if key == "brand_count"
            else f"{assessment[key] / 1000:.3f} 秒",
        )
        for key in facts["assist"]["order"]
    ]


def conclusion(facts):
    if facts["time_applicable"]:
        order = facts["assist"]["order"]
        check(len(order) == len(LABELS) and set(order) == LABELS.keys(), "摘要项目有误")
    return "\n".join(
        [
            "## 核验结论",
            "",
            facts["assessment"]["note"],
            "",
            "| 项目 | 核验结果 |",
            "| --- | ---: |",
            *(f"| {k} | {v} |" for k, v in metrics(facts)),
            "",
        ]
    )


def trace_text(facts):
    lines = ["## 模型与素材来源", "", facts["assessment"]["note"], ""]
    for heading, rows in trace_lines(facts):
        lines.extend(["### " + heading, "", *("- " + row for row in rows), ""])
    lines.extend(["详细参数、摘要及评估状态见 [来源明细](csv/provenance.csv)。", ""])
    return "\n".join(lines)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def linked(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def validate_acceptance(facts: dict) -> None:
    record = facts["acceptance"]
    if record is None:
        return
    job = facts["job"]
    check(
        record["kind"] == "football-acceptance"
        and record["schema_version"] == 1
        and record["job_id"] == job["id"]
        and type(record["revision"]) is int
        and record["revision"] == job["revision"]
        and type(record["version"]) is int
        and record["version"] > 0
        and record["status"] in {"pending", "returned", "accepted", "disputed"},
        "签认对象无效、已过期或与当前修订不匹配",
    )
    snapshot = record["snapshot"]
    if "evidence" in snapshot:
        bound = snapshot["evidence"]
        for name in ("source_sha256", "frames_sha256"):
            check(bound[name] == record[name], "签认证据未绑定当前来源")
        if bound.get("observations_sha256") is not None:
            check(
                facts.get("observations") is not None
                and bound["observations_sha256"] == digest(facts["observations"]),
                "原始观察摘要不匹配",
            )
        check(
            bound["candidates_sha256"] == digest(facts["report"]["evidence"])
            and bound["reviews_sha256"] == digest(facts["report"]["reviews"]),
            "候选或复核摘要不匹配",
        )
    check(
        record["sha256"] == digest(snapshot)
        and record["bundle_sha256"]
        == digest({k: v for k, v in record.items() if k != "bundle_sha256"}),
        "签认记录摘要不匹配",
    )
    check(
        record["report_sha256"] == facts["report_sha256"] == digest(snapshot["report"])
        and record["source_sha256"] == facts["summary"].get("source_sha256")
        and record["frames_sha256"] == facts["summary"]["frames_sha256"],
        "签认关联的报告、来源或帧清单不匹配",
    )
    for name in (
        "job_id",
        "revision",
        "version",
        "report_sha256",
        "frames_sha256",
        "source_sha256",
    ):
        if name in snapshot:
            check(snapshot[name] == record[name], "签认快照标识冲突")
    for name in ("source_sha256", "frames_sha256"):
        if name in snapshot.get("summary", {}):
            check(snapshot["summary"][name] == record[name], "签认快照证据不匹配")
    check(
        type(record["decisions"]) is list
        and (record["status"] != "accepted" or record["decisions"]),
        "缺少签认记录",
    )
    for decision in record["decisions"]:
        check(
            all(decision[k] == record[k] for k in ("revision", "version", "sha256")),
            "签认决定引用了旧快照",
        )
        role = decision["role"]
        check(
            role in ("A", "B")
            and decision["decision"] in ("confirm", "return")
            and decision["actor"] == snapshot["terms"]["party_" + role.lower()]["id"],
            "签认主体与合同不符",
        )
    check(
        len({d["role"] for d in record["decisions"]}) == len(record["decisions"]), "同一方重复签认"
    )
    both = len(record["decisions"]) == 2 and all(
        d["decision"] == "confirm" for d in record["decisions"]
    )
    returned = any(d["decision"] == "return" for d in record["decisions"])
    state = "accepted" if both else "returned" if returned else "pending"
    check(record["status"] in (state, "disputed"), "验收状态和双方意见不一致")


def evidence_files(facts: dict) -> dict[str, str]:
    """核对完整帧清单摘要，把每张图片唯一绑定到帧及用途。"""
    check(
        facts["schema"] in (V1, V2) and facts["job"]["status"] == "finished",
        "报告包版本或任务状态不正确",
    )
    frames, report = facts["frames"], facts["report"]
    check(
        facts["report_sha256"] == digest(report) and report["video_id"] == facts["job"]["video_id"],
        "报告摘要或播出编号不匹配",
    )
    check(facts["summary"]["frames_sha256"] == digest(frames), "帧清单摘要不匹配")
    validate_acceptance(facts)
    _check_trace(facts)
    _check_vote_frames(facts)
    files, refs = {}, {}
    for frame in frames:
        index = frame["frame_index"]
        ref = f"frame:{index}"
        check(type(index) is int and index >= 0 and ref not in refs, "重复或无效的帧编号")
        refs[ref] = frame
        for kind in IMAGES:
            path, sha = frame[kind], frame[kind + "_sha256"]
            if path is None:
                check(sha is None, "缺图时不能保留孤立的图片摘要")
                continue
            match = re.fullmatch(
                r"frames/([0-9]{1,20})/(original|overlay|mask)\.(jpg|jpeg|png)", path
            )
            check(
                match
                and int(match[1]) == index
                and match[2] == kind
                and path not in files
                and DIGEST.fullmatch(sha),
                "图片路径、帧号、类别或摘要不符合交付约定",
            )
            files[path] = sha
    for cid, item in report["evidence"].items():
        frame = refs.get(item["evidence_ref"])
        check(frame and item["id"] == cid, "候选无法定位到证据帧")
        if facts["summary"]["media"]["kind"] != "image":
            check(
                item["start_ms"] == frame["start_ms"]
                and item["end_ms"] == frame["end_ms"]
                and item["cut_id"] == str(frame["cut_id"]),
                "候选与证据帧的时间或镜头不匹配",
            )
    return files


def _listed(root: Path, pinned: str | None) -> tuple[dict[str, str], str]:
    manifest = root / MANIFEST
    check(not linked(manifest) and manifest.is_file(), "找不到安全的校验清单")
    data = manifest.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    check(pinned is None or pinned == actual, "清单摘要与外部记录不符")
    listed = {}
    for line in data.decode("ascii").splitlines():
        sha, sep, name = line.partition("  ")
        check(
            sep
            and DIGEST.fullmatch(sha)
            and name not in listed
            and re.fullmatch(r"[A-Za-z0-9_./-]+", name)
            and all(part not in ("", ".", "..") for part in name.split("/")),
            "清单项重复或格式无效",
        )
        listed[name] = sha
    return listed, actual


def _members(root: Path) -> set[str]:
    seen = set()
    stack = [root]
    while stack:
        for entry in stack.pop().iterdir():
            check(not linked(entry), "报告包内存在链接")
            name = entry.relative_to(root).as_posix()
            if entry.is_dir():
                check(re.fullmatch(r"csv|frames(?:/[0-9]{1,20})?", name), "发现多余目录")
                stack.append(entry)
            else:
                check(entry.is_file() and entry.stat().st_nlink == 1, "发现非常规文件或硬链接")
                seen.add(name)
    seen.discard(MANIFEST)
    return seen


def verify_bundle(root: Path, *, manifest_sha256: str | None = None) -> dict:
    """返回概要。任何失败都抛出异常，不信任清单提供的路径。"""
    root = Path(root)
    check(not linked(root) and root.is_dir(), "核验目录无效")
    listed, actual = _listed(root, manifest_sha256)
    members = _members(root)
    check(members == listed.keys() and "facts.json" in members, "实际文件与清单不一致")
    for name in members:
        check(_hash(root / name) == listed[name], "报告包文件摘要不匹配")
    facts = json.loads((root / "facts.json").read_text(encoding="utf-8"), object_pairs_hook=_unique)
    pictures = evidence_files(facts)
    expected = {
        "facts.json",
        "report.md",
        "verify.py",
        *(f"csv/{t}.csv" for t in TABLES),
        *pictures,
    }
    if facts["pdf"]:
        expected.add("report.pdf")
    if facts["schema"] == V2:
        expected.add("csv/provenance.csv")
        check(members == expected, "报告包成员不完整")
        markdown = (root / "report.md").read_text(encoding="utf-8")
        check(
            trace_text(facts) in markdown and conclusion(facts) in markdown,
            "正文结论或来源与事实文件不符",
        )
        check(
            (root / "csv/provenance.csv").read_bytes() == provenance_csv(facts).encode("utf-8"),
            "来源明细与事实文件不符",
        )
        if "evidence_bytes" in facts["summary"]:
            check(
                sum((root / name).stat().st_size for name in pictures)
                == facts["summary"]["evidence_bytes"],
                "证据字节数不匹配",
            )
    check(
        members == expected and all(listed[name] == sha for name, sha in pictures.items()),
        "事实记录与交付文件或图片摘要不匹配",
    )
    return {"file_count": len(members) + 1, "manifest_sha256": actual, "image_count": len(pictures)}


def main() -> int:
    parser = argparse.ArgumentParser(description="核对足球广告报告及全部本地证据的 SHA-256")
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).parent)
    parser.add_argument("--manifest-sha256", help="通过独立渠道取得的清单 SHA-256")
    args = parser.parse_args()
    try:
        info = verify_bundle(args.root, manifest_sha256=args.manifest_sha256)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        sys.stderr.write("校验未通过。请核对完整清单、报告修订、签认记录和证据文件。\n")
        return 1
    sys.stdout.write(
        f"校验通过。共 {info['file_count']} 个文件，{info['image_count']} 张图片。\n"
        f"SHA256SUMS  {info['manifest_sha256']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

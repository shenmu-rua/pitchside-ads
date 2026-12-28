"""经独立授权的已复核训练录像进入待标池。此模块不写人工标签。"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_bytes, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.data.core.model import PARTS
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export import _replay
from pitchside_ads.football.export_verify import DIGEST, MANIFEST, digest, linked, verify_bundle


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _pairs(items):
    record = dict(items)
    _require(len(record) == len(items), "JSON 不允许重复字段")
    return record


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _sha(value):
    return _text(value) and DIGEST.fullmatch(value) is not None


def _read(path, expected=None):
    _require(path.is_file() and not linked(path), "需要独立的本地文件")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    _require(expected is None or actual == expected, "待标池摘要不一致")
    body = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs)
    _require(isinstance(body, dict), "需要 JSON 对象")
    return body, actual


def _approval(path):
    body, pin = _read(path)
    _require(
        set(body) == {"schema", "version", "matches", "recordings", "reserved_sha256"}
        and body["schema"] == "football-development-v1"
        and _text(body["version"]),
        "开发授权格式或版本无效",
    )
    matches = body["matches"]
    _require(
        isinstance(matches, dict)
        and all(_text(k) for k in matches)
        and len({k.casefold() for k in matches}) == len(matches)
        and set(matches.values()) == set(PARTS),
        "须按比赛明确登记三个分区",
    )
    blocked = body["reserved_sha256"]
    _require(
        isinstance(blocked, list) and all(_sha(x) for x in blocked), "须显式提供保留集摘要列表"
    )
    forbidden = set(blocked)
    records = body["recordings"]
    _require(isinstance(records, list) and records, "没有获准的开发录像")
    by_manifest, videos, files = {}, set(), set()
    for item in records:
        _require(
            isinstance(item, dict)
            and set(item)
            == {"use", "approval", "match_id", "video_id", "source_sha256", "manifest_sha256"}
            and all(_text(v) for v in item.values())
            and item["use"] == "development"
            and matches.get(item["match_id"]) == "train",
            "仅允许已明确授权的训练比赛",
        )
        sha, source, video = (
            item["manifest_sha256"],
            item["source_sha256"],
            item["video_id"].casefold(),
        )
        _require(
            _sha(sha) and _sha(source) and source not in forbidden and sha not in forbidden,
            "来源或报告摘要无效，或命中保留清单",
        )
        _require(
            sha not in by_manifest and video not in videos and source not in files,
            "同一报告、播出或录像只能登记一次",
        )
        videos.add(video)
        files.add(source)
        by_manifest[sha] = item
    return body["version"], pin, by_manifest, forbidden


def _fact(root, allowed):
    _require(
        not root.as_posix().startswith("//") and root.is_dir() and not linked(root),
        "需要独立本机报告目录",
    )
    manifest = root / MANIFEST
    _require(manifest.is_file() and not linked(manifest), "缺失报告清单")
    sha = hash_file(manifest)
    _require(sha in allowed, "报告清单未授权或已重复入池")
    permit = allowed.pop(sha)
    facts, facts_sha = _read(root / "facts.json")
    job, summary = facts["job"], facts["summary"]
    _require(
        job["source_kind"] in ("file", "video")
        and summary["media"]["kind"] == "file"
        and summary["source_sha256"] == permit["source_sha256"]
        and job["video_id"] == permit["video_id"]
        and job["match_id"] == permit["match_id"]
        and type(job["revision"]) is int
        and job["revision"] >= 1,
        "只接收与授权比赛、播出和源文件摘要一致的本地录像",
    )
    verify_bundle(root, manifest_sha256=sha)
    _require(hash_file(root / "facts.json") == facts_sha, "核验期间报告已改变")
    _replay(facts)
    return facts, permit


def _selected(facts, all_frames):
    report = facts["report"]
    groups = defaultdict(list)
    for edit in report["reviews"]:
        if edit["exclude"]:
            candidate = report["evidence"][edit["candidate_id"]]
            groups[candidate["evidence_ref"]].append(
                {
                    "candidate_id": edit["candidate_id"],
                    "start_ms": edit["start_ms"],
                    "end_ms": edit["end_ms"],
                    "review_sha256": digest(edit),
                }
            )
    for row in facts["frames"]:
        events = groups.pop(f"frame:{row['frame_index']}", [])
        if events or all_frames:
            yield row, events
    _require(not groups, "存在无法定位原帧的排除记录")


def _image(raw, sha, width, height):
    _require(hashlib.sha256(raw).hexdigest() == sha, "原图与登记摘要不一致")
    with Image.open(BytesIO(raw)) as image:
        _require(
            image.size == (width, height)
            and image.getexif().get(274, 1) == 1
            and image.format in {"JPEG", "PNG"}
            and not getattr(image, "is_animated", False),
            "原图尺寸、显示方向或格式无效",
        )
        rgb = image.convert("RGB")
        h = hashlib.sha256(f"{width}x{height}:".encode())
        h.update(rgb.tobytes())
        return h.hexdigest(), "jpg" if image.format == "JPEG" else "png"


def _proposals(frame):
    proposals = []
    for logo in frame.get("logos", []):
        if logo.get("reasons"):
            continue
        x = logo["quad"]
        score = logo["score"]
        _require(
            isinstance(x, list)
            and len(x) == 8
            and all(
                type(v) in (int, float)
                and 0 <= v <= (frame["width"] if i % 2 == 0 else frame["height"])
                for i, v in enumerate(x)
            )
            and type(score) in (int, float)
            and 0 <= score <= 1,
            "预标四角或检测分数无效",
        )
        proposals.append({"quad": x, "score": score})
    return proposals


def _collect(reports, approval, target, all_frames):
    _require(type(all_frames) is bool and reports, "须显式指定报告列表和提取范围")
    _require(
        not approval.as_posix().startswith("//") and not target.as_posix().startswith("//"),
        "只允许本机目录",
    )
    version, approval_sha, allowed, blocked = _approval(approval)
    rows, seen = {}, {}
    sources = {}
    for root in reports:
        _require(
            not target.resolve().is_relative_to(root.resolve())
            and not approval.resolve().is_relative_to(root.resolve()),
            "待标目录与授权文件必须独立于报告",
        )
    with new_output(target) as stage:
        for root in reports:
            facts, permit = _fact(root, allowed)
            job = facts["job"]
            manifest = permit["manifest_sha256"]
            sources[manifest] = {
                **permit,
                "revision": job["revision"],
                "report_sha256": facts["report_sha256"],
            }
            group = "m-" + digest(permit["match_id"])[:16]
            for frame, events in _selected(facts, all_frames):
                _require(
                    frame["original"] and frame["original_sha256"] not in blocked,
                    "所选帧缺少原图或命中保留清单",
                )
                original = root / frame["original"]
                _require(
                    not linked(original) and original.resolve().is_relative_to(root.resolve()),
                    "原图路径越界",
                )
                raw = original.read_bytes()
                key, suffix = _image(raw, frame["original_sha256"], frame["width"], frame["height"])
                _require(key not in blocked, "原图像素命中保留清单")
                ref = {
                    "manifest_sha256": manifest,
                    "frame_index": frame["frame_index"],
                    "start_ms": frame["start_ms"],
                    "end_ms": frame["end_ms"],
                    "original_sha256": frame["original_sha256"],
                    "events": events,
                }
                if key in seen:
                    row = rows[seen[key]]
                    _require(row["match_id"] == job["match_id"], "同一画面跨比赛出现，须复核归属")
                    row["references"].append(ref)
                    continue
                name = f"{group}/{key[:24]}.{suffix}"
                _require(name not in rows, "画面标识冲突")
                atomic_write_bytes(stage / "images" / name, raw)
                seen[key] = name
                rows[name] = {
                    "id": name,
                    "match_id": job["match_id"],
                    "split": "train",
                    "status": "unlabeled",
                    "width": frame["width"],
                    "height": frame["height"],
                    "original_sha256": frame["original_sha256"],
                    "pixels_sha256": key,
                    "references": [ref],
                    "proposals": _proposals(frame),
                }
        _require(rows, "未找到符合条件的复核原帧")
        pool = {
            "schema": "football-feedback-v1",
            "approval_sha256": approval_sha,
            "version": version,
            "sources": sources,
            "all_frames": all_frames,
            "items": [rows[k] for k in sorted(rows)],
        }
        write_json(stage / "pool.json", pool)
        return {
            "samples": len(rows),
            "events": sum(len(r["events"]) for item in rows.values() for r in item["references"]),
            "pool_sha256": hash_file(stage / "pool.json"),
        }


def collect_feedback(
    reports: Iterable[Path], approval: Path, target: Path, *, all_frames: bool = False
) -> dict:
    """每次生成一个新快照。调用者须独立保留返回的 pool_sha256。"""
    try:
        return _collect([Path(v) for v in reports], Path(approval), Path(target), all_frames)
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        ArithmeticError,
        Image.DecompressionBombError,
    ):
        raise ConfigError("回流未发布，请核对授权、报告、原帧和目标目录") from None


def read_pool(root: Path, *, pool_sha256: str) -> dict:
    """读取已独立固定摘要的待标池，验证整批训练资格后再交给下游。"""
    root = Path(root)
    try:
        _require(
            _sha(pool_sha256) and not root.as_posix().startswith("//") and not linked(root),
            "需要本地待标池及独立摘要",
        )
        body, _ = _read(root / "pool.json", pool_sha256)
        _require(
            body["schema"] == "football-feedback-v1"
            and body["items"]
            and _sha(body["approval_sha256"]),
            "待标清单格式错误",
        )
        seen = set()
        for row in body["items"]:
            key = row["pixels_sha256"]
            name = row["id"]
            group = "m-" + digest(row["match_id"])[:16]
            _require(
                row["split"] == "train"
                and row["status"] == "unlabeled"
                and _sha(key)
                and key not in seen
                and name in {f"{group}/{key[:24]}.jpg", f"{group}/{key[:24]}.png"}
                and row["references"],
                "待标身份或分区无效",
            )
            seen.add(key)
            for ref in row["references"]:
                src = body["sources"][ref["manifest_sha256"]]
                _require(
                    src["match_id"] == row["match_id"] and src["use"] == "development",
                    "待标样本与来源登记不一致",
                )
            file = root / "images" / name
            _require(
                not linked(file)
                and not linked(file.parent)
                and not linked(root / "images")
                and file.resolve().is_relative_to(root.resolve()),
                "待标图片越界",
            )
            actual, _ = _image(
                file.read_bytes(), row["original_sha256"], row["width"], row["height"]
            )
            _require(key == actual, "待标画面已改变")
        return body
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        ArithmeticError,
        Image.DecompressionBombError,
    ):
        raise ConfigError("待标池损坏或摘要不一致") from None

"""从固定的本地足球报告生成独立区域诊断，不改变原报告、曝光规则和签认。"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from itertools import groupby
from math import fsum
from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import NAME_RE
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export_verify import (
    DIGEST,
    _listed,
    _unique,
    digest,
    linked,
    verify_bundle,
)
from pitchside_ads.football.registry import STAGES


def _require(ok, message):
    if not ok:
        raise ConfigError(message)


def _local(path):
    path = Path(path)
    _require(
        not path.as_posix().startswith("//")
        and ".." not in path.parts
        and not any(linked(p) for p in (path, *path.parents)),
        "只接受本机普通路径，禁止链接和目录回退",
    )
    return path.resolve()


def _bytes(path, pin):
    _require(path.is_file() and path.stat().st_nlink == 1, "归档文件已替换或不存在")
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, "归档文件摘要不一致")
    return raw


def _mask(root, row, layout):
    import numpy as np

    if row["mask"] is None:
        _require(row["mask_sha256"] is None, "缺失的掩膜不能带摘要")
        return None
    # 路径与帧标识已在 verify_bundle 严格核对。只解码本次校验过的原始字节。
    path = _local(root / row["mask"])
    _require(
        path.is_relative_to(root) and path.stat().st_size <= 128 * 1024 * 1024,
        "掩膜不在原核验目录内或超出导出大小上限",
    )
    raw = _bytes(path, row["mask_sha256"])
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        _require(
            image.format == "PNG"
            and image.mode == "L"
            and image.n_frames == 1
            and image.size == (layout.width, layout.height),
            "掩膜须为与原帧同尺寸的单张灰度 PNG",
        )
        values = np.asarray(image)
        _require(not ((values != 0) & (values != 255)).any(), "掩膜只能包含 0 和 255")
        return values == 255


def _count(n):
    return type(n) is int and n >= 0


def _frames(root, facts, layout, stage):
    media = facts["summary"]["media"]
    image = media["kind"] == "image"
    clock = media.get("clock_estimated") or media.get("time_base") not in ("pts", "opencv_pos_msec")
    rows = facts["frames"]
    recorded = set(facts["report"]["evidence"])
    retained = set()
    _require(
        rows
        and (not image or len(rows) == 1)
        and media["kind"] in ("image", "file", "stream")
        and media.get("sampled_frames", len(rows)) == len(rows),
        "核验包缺少完整画面或媒体类型",
    )
    last, previous = -1, None
    shot = 0
    previous_cut = None
    for row in rows:
        idx, start, end, gap = (
            row[k] for k in ("frame_index", "start_ms", "end_ms", "gap_before_ms")
        )
        cut = row["cut_id"]
        _require(
            all(_count(n) for n in (idx, start, end, gap))
            and idx > last
            and (row["source_ms"] is None or _count(row["source_ms"]))
            and type(row["end_estimated"]) is bool
            and (_count(cut) or (isinstance(cut, str) and cut.strip() and len(cut) <= 128))
            and (start == end == gap == 0 if image else start < end)
            and (previous is None or previous + gap <= start),
            "帧序、分镜、时间或断档错误",
        )
        jump = start - previous if previous is not None else 0
        if previous is None or jump or cut != previous_cut:
            shot += 1
        mask = _mask(root, row, layout)
        if mask is None:
            status = "missing_mask"
        elif image:
            status = "image"
        elif clock:
            status = "estimated_clock"
        elif row["end_estimated"]:
            status = "estimated_end"
        else:
            status = "observed"
        details = stage(layout, row, mask)
        logo_status = row.get("logo_status", "unrecorded")
        skipped = row.get("skipped_tiles", 0)
        ignored = row.get("ignored_components", 0)
        _require(
            logo_status
            in ("no_board", "no_model", "no_tiles", "no_logo", "detected", "rejected", "unrecorded")
            and _count(skipped)
            and _count(ignored),
            "缺少可靠的检测范围记录",
        )
        if logo_status != "unrecorded":
            if not row["board_pixels"]:
                expected = ("no_board",)
            elif details["retained"]:
                expected = ("detected",)
            elif details["rejected"]:
                expected = ("rejected",)
            else:
                expected = ("no_model", "no_tiles", "no_logo")
            _require(logo_status in expected, "候选状态与原始四角、栏面或拒绝原因冲突")
        retained.update(c["id"] for c in details["candidates"] if not c["reasons"])
        yield {
            **{
                key: row[key]
                for key in (
                    "frame_index",
                    "start_ms",
                    "end_ms",
                    "cut_id",
                    "source_ms",
                    "end_estimated",
                    "gap_before_ms",
                    "mask_sha256",
                )
            },
            "shot": None if image else shot,
            "unobserved_before_ms": jump,
            "status": status,
            "archived_board_pixels": row["board_pixels"],
            "logo_status": logo_status,
            "skipped_tiles": skipped,
            "ignored_components": ignored,
            **details,
        }
        last, previous, previous_cut = idx, end, cut
    if not image and all("logo_status" in row for row in rows):
        _require(retained == recorded, "原始可用四角与核验报告候选不一致")


def _summary(rows, image):
    def duration(row):
        return row["end_ms"] - row["start_ms"]

    def time_for(*statuses):
        return None if image else sum(duration(row) for row in rows if row["status"] in statuses)

    eligible = [
        (row, 1 if image else duration(row))
        for row in rows
        if row["status"] in ("observed", "image")
    ]
    weight = sum(t for _, t in eligible)
    mass = fsum(row["retained_quad_px"] * t for row, t in eligible)
    values = {}
    for key in rows[0]["regions"]:
        visible = fsum(row["regions"][key]["board_px"] * t for row, t in eligible)
        match = fsum(
            row["regions"][key]["candidate_visible_px"] * t
            for row, t in eligible
            if row["retained_quad_px"]
        )
        values[key] = {
            "mean_board_px": visible / weight if weight else None,
            "candidate_coverage": match / mass if mass else None,
        }
    full = values["full"]
    for result in values.values():
        for key in ("mean_board_px", "candidate_coverage"):
            result[f"delta_{key}"] = result[key] - full[key] if full[key] is not None else None
    return {
        "start_ms": None if image else rows[0]["start_ms"],
        "end_ms": None if image else rows[-1]["end_ms"],
        "first_frame": rows[0]["frame_index"],
        "last_frame": rows[-1]["frame_index"],
        "frame_count": len(rows),
        "eligible_frames": len(eligible),
        "retained_in_eligible_frames": sum(r["retained"] for r, _ in eligible),
        "rejected_in_eligible_frames": sum(r["rejected"] for r, _ in eligible),
        "incomplete_search_frames": sum(
            bool(
                r["skipped_tiles"]
                or r["ignored_components"]
                or r["logo_status"] in ("no_model", "no_tiles", "unrecorded")
            )
            for r in rows
        ),
        "missing_mask_frames": sum(r["status"] == "missing_mask" for r in rows),
        "measured_ms": time_for("observed"),
        "missing_mask_ms": time_for("missing_mask"),
        "estimated_ms": time_for("estimated_end", "estimated_clock"),
        "unobserved_ms": None if image else sum(row["unobserved_before_ms"] for row in rows[1:]),
        "regions": values,
    }


def _state(row):
    if row["status"] != "observed":
        return row["status"]
    if row["regions"]["effective"]["board_px"] > 0:
        return "board_in_effective_region"
    return "outside_effective_region" if row["archived_board_pixels"] else "no_board"


def _timeline(rows, image):
    shots, intervals = [], []
    if not image:
        for shot, items in groupby(rows, key=lambda r: r["shot"]):
            part = list(items)
            identity = {"shot": shot, "cut_id": part[0]["cut_id"]}
            shots.append({**identity, **_summary(part, False)})
            for state, members in groupby(part, key=_state):
                intervals.append({**identity, "state": state, **_summary(list(members), False)})
    return {"total": _summary(rows, image), "shots": shots, "intervals": intervals}


def _audit(root, pin, authorization, rules_file):
    stage = STAGES.get("board-regions")(
        **STAGES.check_params("board-regions", {}, where="football.regions")
    )
    rules = read_yaml(rules_file)
    layout = stage.prepare(rules)
    verify_bundle(root, manifest_sha256=pin)
    listed, _ = _listed(root, pin)
    data = _bytes(_local(root / "facts.json"), listed["facts.json"])
    facts = json.loads(data, object_pairs_hook=_unique)
    summary = facts["summary"]
    media = summary["media"]
    rows = list(_frames(root, facts, layout, stage))
    source = {
        "authorization_ref": authorization,
        "manifest_sha256": pin,
        "schema": facts["schema"],
        "source_sha256": summary.get("source_sha256"),
        "frames_sha256": summary["frames_sha256"],
        "report_sha256": facts["report_sha256"],
        "acceptance_sha256": digest(facts["acceptance"])
        if facts["acceptance"] is not None
        else None,
        "revision": facts["job"]["revision"],
        "kind": media["kind"],
        "clock_estimated": media.get("clock_estimated"),
        "time_base": media.get("time_base"),
        "first_ms": media.get("first_ms"),
        "last_ms": media.get("last_ms"),
        "declared_gap_ms": summary.get("gap_ms", media.get("gap_ms")),
        "dropped_tails": media.get("dropped_tails"),
        "stop_reason": media.get("stop_reason"),
    }
    return {
        "schema": "football-region-audit-v1",
        "scope": "geometry_only",
        "source": source,
        "rules": rules,
        "rules_sha256": digest(rules),
        "frames": rows,
        **_timeline(rows, media["kind"] == "image"),
    }


def audit_regions(
    bundle: Path,
    *,
    manifest_sha256: str,
    authorization_ref: str,
    rules: Path,
    target: Path,
    verify_sha256: str | None = None,
) -> str:
    """发布独立结果或按外部保存的摘要重放。只接收本机已解压的足球报告目录。"""
    try:
        _require(
            isinstance(authorization_ref, str) and NAME_RE.fullmatch(authorization_ref),
            "需要已授权足球画面的许可记录编号",
        )
        _require(
            isinstance(manifest_sha256, str) and DIGEST.fullmatch(manifest_sha256),
            "需要独立保存的原核验包清单摘要",
        )
        root, rules_file, destination = map(_local, (bundle, rules, target))
        _require(
            root.is_dir()
            and rules_file.is_file()
            and not destination.is_relative_to(root)
            and not rules_file.is_relative_to(root),
            "原核验包、规则和输出位置须彼此独立",
        )
        if verify_sha256 is not None:
            _require(
                isinstance(verify_sha256, str)
                and DIGEST.fullmatch(verify_sha256)
                and destination.is_dir()
                and {p.name for p in destination.iterdir()} == {"regions.json"},
                "复核需要原区域报告摘要及独立结果目录",
            )
            raw = _bytes(_local(destination / "regions.json"), verify_sha256)
            prior = json.loads(raw, object_pairs_hook=_unique)
        else:
            _require(not destination.exists(), "请指定全新的区域核对目录")
        result = _audit(root, manifest_sha256, authorization_ref, rules_file)
        expected = digest(result)
        if verify_sha256 is not None:
            _require(digest(prior) == expected, "重算结果与原区域报告不符")
            return verify_sha256
        with new_output(destination) as folder:
            write_json(folder / "regions.json", result)
            return hash_file(folder / "regions.json")
    except ImportError:
        raise ConfigError("区域复核需要 NumPy 和 OpenCV", hint="uv sync --extra infer") from None
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        RecursionError,
        ArithmeticError,
        Image.DecompressionBombError,
    ):
        raise ConfigError(
            "区域复核失败，请检查本机报告包、原始清单、规则、掩膜和时间记录"
        ) from None

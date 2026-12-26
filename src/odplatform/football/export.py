"""足球场边广告第三方核验包。只使用当前任务快照和本地图片，不依赖服务层。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict
from io import BytesIO
from math import isclose
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from PIL import Image

from odplatform.common.errors import ConfigError
from odplatform.common.fileio import atomic_write_bytes, atomic_write_text, write_json
from odplatform.common.fingerprint import hash_file
from odplatform.football import export_verify
from odplatform.football.export_pdf import write_pdf
from odplatform.football.export_tables import write_report
from odplatform.football.export_verify import (
    DIGEST,
    MANIFEST,
    check,
    digest,
    evidence_files,
    linked,
    verify_bundle,
)
from odplatform.football.exposure import Candidate, Observation, Rate, Review, Rules

_JOB = (
    "id",
    "video_id",
    "match_id",
    "match_name",
    "source_kind",
    "title",
    "revision",
    "status",
    "created_at",
    "updated_at",
)
_SUMMARY = ("media", "source_sha256", "frames_sha256", "stages", "limitations")
_FIELDS = ("observed_ms", "board_visible_ms", "known_ms", "unknown_ms", "brand_count")
_PRIVATE = re.compile(
    r"(?i)(?:[a-z]:[\\/]|\\|(?:[a-z][a-z0-9+.-]*):/{2}|(?:^|[\s'\"=:(：])(?:/|\.\./|~/)"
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


def _ordering(assist: dict | None) -> dict:
    # 永远不复制辅助服务的文字、数值、地址或错误。顺序也必须完整合法。
    order = (
        assist.get("order")
        if isinstance(assist, dict)
        and assist.get("mode") == "external"
        and assist.get("reason") == "ok"
        else None
    )
    if (
        type(order) is list
        and len(order) == len(_FIELDS)
        and all(type(k) is str for k in order)
        and set(order) == set(_FIELDS)
    ):
        return {"mode": "external", "order": order}
    return {"mode": "local", "order": list(_FIELDS)}


def _replay(facts: dict) -> None:
    """重放已有阶段，不在导出器内维护第二份计时、估值和复核算法。"""
    from odplatform.football.registry import STAGES

    report, frames = facts["report"], facts["frames"]
    image = facts["summary"]["media"]["kind"] == "image"
    check(not image or len(frames) == 1, "单图只能包含一条观察记录")
    grouped = defaultdict(list)
    for item in report["evidence"].values():
        grouped[item["evidence_ref"]].append(
            Candidate(**{k: item[k] for k in Candidate.__dataclass_fields__})
        )
    observations = []
    previous, end = -1, 0
    for row in frames:
        index = row["frame_index"]
        w, h, count = row["width"], row["height"], row["board_pixels"]
        check(
            index > previous
            and all(type(n) is int for n in (w, h, count))
            and min(w, h) > 0
            and 0 <= count <= w * h
            and type(row["area_ratio"]) in (float, int)
            and isclose(count / (w * h), row["area_ratio"], abs_tol=1e-6),
            "帧序、画面尺寸、广告栏像素或面积占比不一致",
        )
        previous = index
        a, b = row["start_ms"], row["end_ms"]
        check(
            all(type(v) is int and v >= 0 for v in (a, b, row["gap_before_ms"]))
            and (
                row["source_ms"] is None
                or (type(row["source_ms"]) is int and row["source_ms"] >= 0)
            )
            and type(row["end_estimated"]) is bool
            and type(row["cut_id"]) in (int, str)
            and (a == b == 0 if image else end <= a < b),
            "帧时间、估算标志或镜头边界无效",
        )
        end = b
        if not image:
            observations.append(
                Observation(a, b, str(row["cut_id"]), count > 0, tuple(grouped[f"frame:{index}"]))
            )
    if facts["observations"] is not None:
        raw = facts["observations"]
        check(len(raw) == len(observations), "原始观察与当前帧数量不符")
        for original, computed in zip(raw, observations, strict=True):
            expected = asdict(computed)
            expected["candidates"] = sorted(expected["candidates"], key=lambda c: c["id"])
            actual = {
                **original,
                "candidates": sorted(original["candidates"], key=lambda c: c["id"]),
            }
            check(digest(actual) == digest(expected), "原始观察与当前报告证据不一致")
    rules = Rules(**report["rules"])
    rates = [Rate(**item) for item in report["rates"]]
    reviews = [
        Review(**{k: item[k] for k in Review.__dataclass_fields__}) for item in report["reviews"]
    ]
    check(not image or (not rates and not reviews), "单图不支持计时复核和估价")
    replay = STAGES.get("exposure")()(
        report["video_id"], observations, rules, rates=rates, reviews=reviews
    )
    check(digest(replay) == facts["report_sha256"], "从帧证据和复核记录重算的曝光结果与报告不一致")


def _snapshot(job, frames, acceptance, assist) -> dict:
    check(
        type(job) is dict
        and type(frames) is list
        and type(job.get("report")) is dict
        and type(job.get("revision")) is int
        and job["revision"] > 0,
        "需要已完成任务的当前报告",
    )
    summary = {k: job["summary"].get(k) for k in _SUMMARY}
    media = summary["media"]
    check(
        media["kind"] in ("file", "stream", "image")
        and isinstance(summary["limitations"], list)
        and all(type(v) is str for v in summary["limitations"])
        and type(summary["stages"]) is dict
        and all(type(v) is str for v in summary["stages"].values()),
        "缺少来源、阶段或限制记录",
    )
    check(
        summary["source_sha256"] is None or DIGEST.fullmatch(summary["source_sha256"]),
        "源文件摘要无效",
    )
    if media.get("sampled_frames") is not None:
        check(media["sampled_frames"] == len(frames), "采样帧数与清单不符")
    image = media["kind"] == "image"
    prior = job.get("original_report")
    if prior is not None:
        check(
            prior["video_id"] == job["video_id"]
            and digest(prior["evidence"]) == digest(job["report"]["evidence"]),
            "原始候选证据发生变化",
        )
    if acceptance is not None:
        snapshot = acceptance["snapshot"]
        for field in ("summary", "config"):
            if field in snapshot:
                check(digest(snapshot[field]) == digest(job[field]), "签认快照与当前配置不一致")
    facts = {
        "schema": "football-report-package-v1",
        "job": {k: job.get(k) for k in _JOB},
        "summary": summary,
        "frames": frames,
        "observations": job.get("observations"),
        "report": job["report"],
        "report_sha256": digest(job["report"]),
        "audit": job.get("audit", []),
        "acceptance": acceptance,
        "assist": None if image else _ordering(assist),
        "time_applicable": not image,
        "pdf": False,
    }
    # 冻结以免调用方在核验与写入之间改变引用的数据。
    facts = json.loads(json.dumps(facts, ensure_ascii=False, allow_nan=False))
    _safe(facts)
    evidence_files(facts)
    _replay(facts)
    return facts


def _copy_evidence(facts: dict, root: Path, folder: Path) -> None:
    for frame in facts["frames"]:
        for kind in export_verify.IMAGES:
            name = frame[kind]
            if name is None:
                continue
            path = root
            for part in name.split("/"):
                path = path / part
                check(not linked(path), "证据图片路径不能包含链接或目录联接")
            check(
                path.is_file()
                and path.resolve(strict=True).is_relative_to(root)
                and path.stat().st_nlink == 1
                and path.stat().st_size <= 128 * 1024 * 1024,
                "证据图不存在、含硬链接或体积异常",
            )
            data = path.read_bytes()
            expected = "PNG" if name.endswith(".png") else "JPEG"
            with Image.open(BytesIO(data), formats=[expected]) as picture:
                check(
                    picture.size == (frame["width"], frame["height"])
                    and not getattr(picture, "is_animated", False),
                    "证据图尺寸或格式与原记录不符",
                )
                picture.load()
                check(
                    not (
                        set(picture.info)
                        & {"exif", "comment", "xmp", "icc_profile", "photoshop", "iptc"}
                    )
                    and not getattr(picture, "text", {})
                    and not any(label != "APP0" for label, _ in getattr(picture, "applist", [])),
                    "证据图带有额外元数据，请使用干净的取证输出",
                )
            check(
                data.endswith(b"IEND\xaeB\x60\x82" if expected == "PNG" else b"\xff\xd9"),
                "证据图有异常尾部",
            )
            atomic_write_bytes(folder / name, data)
            check(hash_file(folder / name) == frame[kind + "_sha256"], "证据图片摘要不匹配")


def _pack(folder: Path, archive: Path) -> dict:
    atomic_write_bytes(folder / "verify.py", Path(export_verify.__file__).read_bytes())
    entries = sorted(
        (f.relative_to(folder).as_posix(), f) for f in folder.rglob("*") if f.is_file()
    )
    manifest = "".join(f"{hash_file(f)}  {name}\n" for name, f in entries)
    atomic_write_text(folder / MANIFEST, manifest)
    info = verify_bundle(folder)
    with ZipFile(archive, "x", allowZip64=True) as z:
        for name, file in [*entries, (MANIFEST, folder / MANIFEST)]:
            item = ZipInfo(name)
            item.compress_type = ZIP_STORED if name.startswith("frames/") else ZIP_DEFLATED
            item.file_size = file.stat().st_size
            with file.open("rb") as src, z.open(item, "w") as dst:
                copyfileobj(src, dst, 1024 * 1024)
    with ZipFile(archive) as z:
        check(z.testzip() is None, "压缩包校验未通过")
    return {**info, "archive_sha256": hash_file(archive)}


def _publish(job, frames, media_root, target, acceptance, assist) -> dict:
    check(
        not any(
            str(p).startswith(("//", "\\\\")) or linked(p)
            for p in (media_root, target, target.parent)
        ),
        "仅允许独立的本机目录",
    )
    root = media_root.resolve(strict=True)
    archive = target.with_name(target.name + ".zip")
    check(
        root.is_dir() and not target.exists() and not archive.exists() and not linked(archive),
        "需要可读的证据根目录和全新的目标目录与 ZIP 文件名",
    )
    facts = _snapshot(job, frames, acceptance, assist)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=target.parent) as staging:
        folder, packed = Path(staging) / "bundle", Path(staging) / "bundle.zip"
        folder.mkdir()
        _copy_evidence(facts, root, folder)
        facts["pdf_reason"] = write_pdf(folder, facts)
        facts["pdf"] = facts["pdf_reason"] is None
        write_report(folder, facts)
        write_json(folder / "facts.json", facts)
        result = _pack(folder, packed)
        # 同文件系统的独占发布。已存在文件绝不被替换。
        archive.hardlink_to(packed)
        try:
            check(not target.exists() and not linked(target), "目标目录已被占用")
            for attempt in range(4):
                try:
                    folder.rename(target)
                    break
                except PermissionError as exc:
                    # Windows 上新写入的文件可能被短暂扫描锁定。不能替换他人文件。
                    if (
                        attempt == 3
                        or getattr(exc, "winerror", None) not in (5, 32)
                        or target.exists()
                        or linked(target)
                    ):
                        raise
                    sleep(0.05 * (attempt + 1))
        except BaseException:
            if archive.samefile(packed):
                archive.unlink()
            raise
    return {
        **result,
        "directory": target.name,
        "archive": archive.name,
        "pdf": facts["pdf"],
        "pdf_reason": facts["pdf_reason"],
    }


def export_report(
    job: dict,
    frames: list[dict],
    media_root: Path,
    target: Path,
    *,
    acceptance: dict | None = None,
    assist: dict | None = None,
) -> dict:
    """导出到新目录和旁边的 ZIP。返回相对文件名、文件数与摘要，不回显本机路径。"""
    try:
        return _publish(job, frames, Path(media_root), Path(target), acceptance, assist)
    except (
        ConfigError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
        Image.DecompressionBombError,
    ):
        raise ConfigError(
            "报告导出失败，请核对当前修订、帧清单、证据图片、签认及新目标目录"
        ) from None

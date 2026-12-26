"""离线核对解压后的足球报告与清单。只依赖 Python 3.12 标准库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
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
        facts["schema"] == "football-report-package-v1" and facts["job"]["status"] == "finished",
        "报告包版本或任务状态不正确",
    )
    frames, report = facts["frames"], facts["report"]
    check(
        facts["report_sha256"] == digest(report) and report["video_id"] == facts["job"]["video_id"],
        "报告摘要或播出编号不匹配",
    )
    check(facts["summary"]["frames_sha256"] == digest(frames), "帧清单摘要不匹配")
    validate_acceptance(facts)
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
    facts = json.loads((root / "facts.json").read_text(encoding="utf-8"))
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

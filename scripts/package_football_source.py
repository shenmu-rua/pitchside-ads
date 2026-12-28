"""Build and verify a deterministic backend source delivery archive.
The archive is a course-source package, not an installer. It contains only the
explicitly allow-listed Python backend and selected project metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile, ZipInfo

SCHEMA = "football-source-delivery-v1"
MANIFEST_NAME = "SOURCE-MANIFEST.json"
_FIXED_DATE = (1980, 1, 1, 0, 0, 0)
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_PRIVATE_PATH = re.compile(
    r"(?i)(?:[a-z]:[\\/]+users[\\/]+(?!<|user(?:name)?(?:[\\/]|$)|me(?:[\\/]|$))"
    r"[a-z0-9._-]+|/(?:users|home)/(?!<|user(?:name)?(?:/|$)|me(?:/|$)|demo(?:/|$))"
    r"[a-z0-9._-]+)"
)
_SECRET = re.compile(
    r"(?i)-----begin [^-]*private key-----|"
    r"\bbearer\s+[a-z0-9._~-]{16,}|"
    r"\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*"
    r"[\"']?(?!<|none\b|null\b|changeme\b|\$\{)[a-z0-9+/_.=-]{8,}"
)
_ALLOWED_PREFIXES = (
    "src/pitchside_ads/",
    "apps/api/src/pitchside_api/",
)
_ALLOWED_FILES = frozenset(
    {
        "AGENT.md",
        "AGENTS.md",
        ".gitattributes",
        ".python-version",
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "pitchside-workspace.yaml",
        "apps/api/README.md",
        "apps/api/pyproject.toml",
        "docs/engineering-audit.md",
        "docs/football.md",
        "docs/football-graduation.md",
        "docs/requirements/D10-deploy.md",
        "docs/adr/0032-monorepo-uv-workspace.md",
        "docs/adr/0034-single-host-containers.md",
        "docs/adr/0041-football-report-package.md",
        "scripts/package_football_source.py",
        "docs/football-source-delivery.md",
    }
)
_BINARY_SUFFIXES = frozenset(
    {".pt", ".onnx", ".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov", ".db", ".sqlite", ".zip"}
)


class DeliveryError(RuntimeError):
    """The source package cannot be built or verified safely."""


def _is_allowed(path: str) -> bool:
    return path in _ALLOWED_FILES or path.startswith(_ALLOWED_PREFIXES)


def _normal_path(path: str) -> str:
    if not path or "\\" in path:
        raise DeliveryError(f"invalid member path: {path!r}")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        raise DeliveryError(f"unsafe member path: {path!r}")
    normalized = pure.as_posix()
    if normalized != path or not _is_allowed(normalized):
        raise DeliveryError(f"path outside source allow-list: {path!r}")
    if Path(normalized).suffix.lower() in _BINARY_SUFFIXES:
        raise DeliveryError(f"binary or runtime artifact is not source: {path!r}")
    return normalized


def _check_text(path: str, data: bytes) -> None:
    if b"\x00" in data:
        raise DeliveryError(f"binary content in source member: {path}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DeliveryError(f"non-UTF-8 source member: {path}") from exc
    if _PRIVATE_PATH.search(text):
        raise DeliveryError(f"private absolute path in source member: {path}")
    if _SECRET.search(text):
        raise DeliveryError(f"credential-like literal in source member: {path}")


def _git(repo: Path, *args: str) -> bytes:
    env = os.environ.copy()
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    env.setdefault("GIT_CONFIG_GLOBAL", "NUL" if os.name == "nt" else "/dev/null")
    command = ["git", "-c", "core.hooksPath=/dev/null", *args]
    try:
        result = subprocess.run(command, cwd=repo, env=env, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", b"").decode("utf-8", "replace").strip()
        raise DeliveryError(f"git command failed: {' '.join(command)} {detail}") from exc
    return result.stdout


def _commit(repo: Path, requested: str) -> str:
    raw = _git(repo, "rev-parse", "--verify", f"{requested}^{{commit}}").decode().strip()
    if not _COMMIT_RE.fullmatch(raw):
        raise DeliveryError("git did not return a full commit id")
    return raw


def _check_clean(repo: Path) -> None:
    status = _git(repo, "status", "--porcelain=v1", "--untracked-files=all").decode()
    if status:
        raise DeliveryError("repository must be clean before source delivery")


def _entries(repo: Path, commit: str) -> list[tuple[str, str]]:
    roots = [*_ALLOWED_PREFIXES, *sorted(_ALLOWED_FILES)]
    raw = _git(repo, "ls-tree", "-r", "-z", commit, "--", *roots)
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for record in raw.split(b"\0"):
        if not record:
            continue
        header, path_bytes = record.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        path = _normal_path(path_bytes.decode("utf-8"))
        if path in seen:
            raise DeliveryError(f"duplicate tree path: {path}")
        seen.add(path)
        if kind != "blob" or mode != "100644":
            raise DeliveryError(f"non-regular source member: {path}")
        entries.append((path, oid))
    if "scripts/package_football_source.py" not in seen:
        raise DeliveryError("source delivery script is missing from the selected commit")
    for prefix in _ALLOWED_PREFIXES:
        if f"{prefix}__init__.py" not in seen:
            raise DeliveryError(f"missing {prefix} in selected commit, use its matching builder")
    return sorted(entries)


def _blob(repo: Path, oid: str) -> bytes:
    return _git(repo, "cat-file", "blob", oid)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(commit: str, files: Iterable[tuple[str, bytes]]) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "commit": commit,
        "scope": "backend source and selected course metadata",
        "installer": False,
        "files": [{"path": p, "size": len(d), "sha256": _sha256(d)} for p, d in files],
    }


def _zip_info(name: str) -> ZipInfo:
    info = ZipInfo(name, _FIXED_DATE)
    info.compress_type = ZIP_STORED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def build(repo: Path, output: Path, requested_commit: str = "HEAD") -> dict[str, object]:
    repo, output = repo.resolve(), output.resolve()
    if output.exists():
        raise DeliveryError(f"refusing to overwrite existing output: {output}")
    _check_clean(repo)
    commit = _commit(repo, requested_commit)
    files = []
    for path, oid in _entries(repo, commit):
        data = _blob(repo, oid)
        _check_text(path, data)
        files.append((path, data))
    manifest_data = (
        json.dumps(_manifest(commit, files), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
    ) as temporary:
        temp_path = Path(temporary.name)
    try:
        with ZipFile(temp_path, "w", compression=ZIP_STORED) as archive:
            for path, data in files:
                archive.writestr(_zip_info(path), data)
            archive.writestr(_zip_info(MANIFEST_NAME), manifest_data)
        temp_path.replace(output)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return {
        "archive": output.name,
        "archive_sha256": _sha256(output.read_bytes()),
        "commit": commit,
        "file_count": len(files),
        "manifest": MANIFEST_NAME,
    }


def verify(archive_path: Path, expected_sha256: str | None = None) -> dict[str, object]:
    archive_path = archive_path.resolve()
    if not archive_path.is_file():
        raise DeliveryError(f"archive does not exist: {archive_path}")
    archive_bytes = archive_path.read_bytes()
    if expected_sha256 and _sha256(archive_bytes) != expected_sha256.lower():
        raise DeliveryError("archive SHA-256 does not match the trusted digest")
    with ZipFile(archive_path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or MANIFEST_NAME not in names:
            raise DeliveryError("archive member list is invalid")
        for info in infos:
            name = info.filename
            if name.endswith("/") or (name != MANIFEST_NAME and _normal_path(name) != name):
                raise DeliveryError(f"unsafe archive member: {name!r}")
            if info.compress_type != ZIP_STORED or info.date_time != _FIXED_DATE:
                raise DeliveryError(f"non-deterministic ZIP metadata: {name}")
            if ((info.external_attr >> 16) & 0o170000) != 0o100000:
                raise DeliveryError(f"non-regular ZIP member: {name}")
        try:
            manifest = json.loads(archive.read(MANIFEST_NAME))
        except json.JSONDecodeError as exc:
            raise DeliveryError("manifest is not valid JSON") from exc
        if manifest.get("schema") != SCHEMA or manifest.get("installer") is not False:
            raise DeliveryError("unsupported source manifest")
        commit, files = manifest.get("commit"), manifest.get("files")
        if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
            raise DeliveryError("manifest commit is invalid")
        if not isinstance(files, list) or not files:
            raise DeliveryError("manifest file list is invalid")
        expected_names = {item.get("path") for item in files if isinstance(item, dict)}
        if None in expected_names or expected_names | {MANIFEST_NAME} != set(names):
            raise DeliveryError("archive members do not match manifest")
        for item in files:
            if not isinstance(item, dict):
                raise DeliveryError("manifest file entry is invalid")
            path = _normal_path(item.get("path", ""))
            if path == MANIFEST_NAME:
                raise DeliveryError("manifest cannot list itself")
            data = archive.read(path)
            if item.get("size") != len(data) or item.get("sha256") != _sha256(data):
                raise DeliveryError(f"manifest hash mismatch: {path}")
            _check_text(path, data)
    return {
        "archive": archive_path.name,
        "archive_sha256": _sha256(archive_bytes),
        "commit": manifest["commit"],
        "file_count": len(files),
        "manifest": MANIFEST_NAME,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--repo", type=Path, default=Path.cwd())
    build_parser.add_argument("--commit", default="HEAD")
    build_parser.add_argument("--output", type=Path, required=True)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("archive", type=Path)
    verify_parser.add_argument("--sha256")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = (
            build(args.repo, args.output, args.commit)
            if args.command == "build"
            else verify(args.archive, args.sha256)
        )
    except DeliveryError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    sys.stdout.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

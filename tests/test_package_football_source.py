from __future__ import annotations

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest

_MODULE = Path(__file__).parents[1] / "scripts" / "package_football_source.py"
_SPEC = importlib.util.spec_from_file_location("package_football_source", _MODULE)
assert _SPEC and _SPEC.loader
source = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(source)


def test_normal_path_rejects_escape() -> None:
    with pytest.raises(source.DeliveryError):
        source._normal_path("../secret.txt")


def test_incomplete_source_tree_cannot_be_packaged(tmp_path, monkeypatch):
    paths = ("scripts/package_football_source.py", "src/pitchside_ads/__init__.py")
    tree = "".join(f"100644 blob {'a' * 40}\t{path}\0" for path in paths)
    monkeypatch.setattr(source, "_git", lambda *_: tree.encode())
    with pytest.raises(source.DeliveryError, match="pitchside_api"):
        source._entries(tmp_path, "b" * 40)


@pytest.mark.parametrize(
    "name", ["var/private/football-llm.dpapi", ".env", "var/football/football.sqlite3"]
)
def test_local_settings_are_outside_source_scope(name: str) -> None:
    with pytest.raises(source.DeliveryError, match="outside source allow-list"):
        source._normal_path(name)


def test_private_path_is_rejected() -> None:
    with pytest.raises(source.DeliveryError):
        source._check_text("README.md", b"private C:/Users/alice/Desktop/file")


def test_manifest_is_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs = {
        "src/pitchside_ads/__init__.py": b"__version__ = '0'\n",
        "scripts/package_football_source.py": b"# builder\n",
    }
    oids = {name: "a" * 40 for name in blobs}
    monkeypatch.setattr(source, "_check_clean", lambda repo: None)
    monkeypatch.setattr(source, "_commit", lambda repo, requested: "b" * 40)
    monkeypatch.setattr(source, "_entries", lambda repo, commit: sorted(oids.items()))
    monkeypatch.setattr(
        source,
        "_blob",
        lambda repo, oid: blobs[next(name for name, value in oids.items() if value == oid)],
    )
    first = source.build(tmp_path, tmp_path / "one.zip")
    second = source.build(tmp_path, tmp_path / "two.zip")
    assert first["archive_sha256"] == second["archive_sha256"]
    assert source.verify(tmp_path / "one.zip")["file_count"] == 2


def test_verify_rejects_extra_member(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blobs = {
        "src/pitchside_ads/__init__.py": b"__version__ = '0'\n",
        "scripts/package_football_source.py": b"# builder\n",
    }
    oids = {name: "a" * 40 for name in blobs}
    monkeypatch.setattr(source, "_check_clean", lambda repo: None)
    monkeypatch.setattr(source, "_commit", lambda repo, requested: "c" * 40)
    monkeypatch.setattr(source, "_entries", lambda repo, commit: sorted(oids.items()))
    monkeypatch.setattr(
        source,
        "_blob",
        lambda repo, oid: blobs[next(name for name, value in oids.items() if value == oid)],
    )
    source.build(tmp_path, tmp_path / "source.zip")
    with ZipFile(tmp_path / "source.zip", "a") as archive:
        archive.writestr("unexpected.txt", b"bad")
    with pytest.raises(source.DeliveryError):
        source.verify(tmp_path / "source.zip")

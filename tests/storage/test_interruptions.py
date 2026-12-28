import json
import os
import stat
from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.reset import trash
from pitchside_ads.reset.restore import restore as restore_trash
from pitchside_ads.storage import inputs
from pitchside_ads.storage.inventory import archive_folder


def _files(folder):
    return {
        p.relative_to(folder).as_posix(): (hash_file(p), p.stat().st_mtime_ns, p.stat().st_mode)
        for p in folder.rglob("*")
        if p.is_file()
    }


def _plan(c):
    return inputs.archive(c.ref, c.ids)["sha256"]


@pytest.mark.parametrize("what", ["manifest", "object", "extra", "conflict"])
def test_restore_fails_closed(copies, what):
    c = copies
    token = _plan(c)
    inputs.archive(c.ref, c.ids, apply=token)
    folder = archive_folder(token)
    if what == "manifest":
        (folder / "manifest.json").write_bytes(b"{}")
    elif what == "object":
        next((folder / "objects").iterdir()).write_bytes(b"wrong")
    elif what == "extra":
        (folder / "extra").write_bytes(b"no")
    else:
        (c.runs[-1] / "data" / c.one).write_bytes(b"user change")
    before = _files(c.ws)
    with pytest.raises(PitchsideError):
        inputs.restore(token, apply=True)
    assert _files(c.ws) == before


def test_interrupt_during_move(copies, monkeypatch):
    c = copies
    token = _plan(c)
    old = trash.move_entry
    count = 0

    def interrupt(source, target):
        nonlocal count
        count += 1
        old(source, target)
        if count == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(trash, "move_entry", interrupt)
    before = _files(c.ws / "runs")
    with pytest.raises(KeyboardInterrupt):
        inputs.archive(c.ref, c.ids, apply=token)
    assert inputs.verify(token)["verified"]
    (batch,) = trash.list_trash()
    assert batch.status == "moving"
    restore_trash(batch.id, command="synthetic")
    assert _files(c.ws / "runs") == before and not trash.list_trash()


def test_interrupt_after_first_release(copies, monkeypatch):
    c = copies
    before = _files(c.ws / "runs")
    token = _plan(c)
    old = Path.unlink

    def interrupt(self, *args, **kwargs):
        old(self, *args, **kwargs)
        if "trash" in self.parts and self.suffix == ".png":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        with pytest.raises(KeyboardInterrupt):
            inputs.archive(c.ref, c.ids, apply=token)
    (batch,) = trash.list_trash()
    restore_trash(batch.id, command="synthetic")
    assert inputs.restore(token)["restore_files"] == 1
    assert inputs.restore(token, apply=True)["applied"]
    assert _files(c.ws / "runs") == before


def test_cli_preview(copies):
    c = copies
    before = _files(c.ws)
    args = ["storage", "archive", c.ref, *[x for rid in c.ids for x in ("--run", rid)]]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["files"] == 9
    assert _files(c.ws) == before


def test_detect_reparse_point(copies, monkeypatch):
    old = Path.lstat
    trap = copies.runs[-1] / "data" / "train"

    class Marker:
        st_mode = stat.S_IFDIR
        st_file_attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT

    monkeypatch.setattr(Path, "lstat", lambda p: Marker() if p == trap else old(p))
    with pytest.raises(PitchsideError, match="重解析点"):
        _plan(copies)


@pytest.mark.skipif(os.name != "nt", reason="Windows 备用数据流")
def test_alternate_data_stream(copies):
    file = copies.runs[-1] / "data" / copies.one
    Path(str(file) + ":keep").write_bytes(b"private data")
    with pytest.raises(PitchsideError, match="额外数据流"):
        _plan(copies)
    assert Path(str(file) + ":keep").read_bytes() == b"private data"

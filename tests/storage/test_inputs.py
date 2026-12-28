import os
import shutil
from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.reset import trash
from pitchside_ads.reset.empty import empty_trash
from pitchside_ads.reset.maintenance import exclusive
from pitchside_ads.storage import inputs
from pitchside_ads.storage.inventory import archive_folder, digest


def _files(folder):
    return {
        p.relative_to(folder).as_posix(): (
            hash_file(p),
            p.stat().st_size,
            p.stat().st_mtime_ns,
            p.stat().st_mode,
        )
        for p in folder.rglob("*")
        if p.is_file()
    }


def _plan(c):
    return inputs.archive(c.ref, c.ids)


def _apply(c):
    return inputs.archive(c.ref, c.ids, apply=_plan(c)["sha256"])


def test_roundtrip_detached(copies):
    c = copies
    before = _files(c.ws)
    plan = inputs.archive(c.ref, c.ids, details=True)
    assert _files(c.ws) == before and plan["applied"] is False
    assert plan["files"] == 9 and plan["objects"] == 3
    assert plan["input_bytes"] == plan["unique_bytes"] * 3
    assert (
        plan["sha256"]
        == digest(plan["manifest"])
        == inputs.archive(c.ref, list(reversed(c.ids)))["sha256"]
    )
    token = plan["sha256"]
    result = inputs.archive(c.ref, c.ids, apply=token)
    assert result["applied"] and not trash.list_trash()
    assert inputs.verify(token)["verified"]
    after = _files(c.ws)
    for name, desc in before.items():
        if name.startswith("runs/") and "/data/" in name and name.endswith(".png"):
            assert name not in after
        else:
            assert after[name] == desc
    assert _files(c.raw) and all(
        f.stat().st_nlink == 1 for f in (archive_folder(token) / "objects").iterdir()
    )
    assert inputs.restore(token)["restore_files"] == 9
    assert inputs.restore(token, apply=1)["applied"] is False and _files(c.ws) == after
    c.version.path.rename(c.version.path.with_name("detached"))
    c.raw.rename(c.raw.with_name("detached"))
    assert inputs.verify(token)["verified"]
    assert inputs.restore(token, apply=True)["applied"]
    assert inputs.restore(token, apply=True)["restore_files"] == 0
    recovered = _files(c.ws)
    assert all(recovered[n] == v for n, v in before.items() if n.startswith("runs/"))
    (c.runs[0] / "data" / c.one).write_bytes(b"changed after restore")
    assert inputs.verify(token)["verified"]
    assert hash_file(c.runs[1] / "data" / c.one) == hash_file(c.runs[2] / "data" / c.one)
    with pytest.raises(PitchsideError):
        inputs.restore(token, apply=True)


@pytest.mark.parametrize(
    "case",
    [
        "tamper",
        "missing",
        "extra",
        "published",
        "failed",
        "simulated",
        "aliases",
        "version",
        "id",
        "hardlink",
    ],
)
def test_reject_before_moving(copies, case):
    c = copies
    folder = c.runs[-1]
    image = folder / "data" / c.one
    if case == "tamper":
        image.write_bytes(b"unique data")
    elif case == "missing":
        image.unlink()
    elif case == "extra":
        image.with_name("extra.png").write_bytes(b"unique")
    elif case == "published":
        temp = c.export / c.one
        temp.unlink()
        temp.write_bytes(b"changed")
    elif case == "hardlink":
        image.unlink()
        image.hardlink_to(c.export / c.one)
    elif case in ("simulated", "aliases"):
        card = read_json(folder / "model.json")
        card[case] = True if case == "simulated" else ["prod"]
        write_json(folder / "model.json", card)
    else:
        record = read_json(folder / "run.json")
        if case == "failed":
            record["status"] = "failed"
        elif case == "id":
            record["ref"] = "unsafe"
        else:
            record["inputs"]["dataset"] = "board@ffffffffffff"
        write_json(folder / "run.json", record)
    before = _files(c.ws)
    with pytest.raises(PitchsideError):
        _plan(c)
    assert _files(c.ws) == before


@pytest.mark.parametrize(
    "ref,ids",
    [
        ("../board@f0ada83eb26d", None),
        ("board@latest", None),
        (None, ["../runs", "x"]),
        (None, []),
        (None, ["20261226-110000-f000"] * 2),
    ],
)
def test_invalid_identity(copies, ref, ids):
    with pytest.raises(PitchsideError):
        inputs.archive(ref or copies.ref, ids if ids is not None else copies.ids)


def test_changes_invalidate_approval(copies):
    c = copies
    token = _plan(c)["sha256"]
    image = c.runs[0] / "data" / c.one
    os.utime(image, ns=(1800000000000000000,) * 2)
    for bad in (True, "", token):
        with pytest.raises(PitchsideError):
            inputs.archive(c.ref, c.ids, apply=bad)
    assert image.exists() and not archive_folder(token).exists() and not trash.list_trash()


def test_locked(copies):
    c = copies
    plan = _plan(c)
    with exclusive():
        with pytest.raises(PitchsideError):
            inputs.archive(c.ref, c.ids, apply=plan["sha256"])
        with pytest.raises(PitchsideError):
            empty_trash([], command="synthetic")
    assert _apply(c)["applied"]


def test_insufficient_space(copies, monkeypatch):
    c = copies
    original = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    plan = _plan(c)
    assert plan["shortfall_bytes"] > 0
    with pytest.raises(PitchsideError):
        inputs.archive(c.ref, c.ids, apply=plan["sha256"])
    assert not archive_folder(plan["sha256"]).exists()
    monkeypatch.setattr(shutil, "disk_usage", original)
    token = _apply(c)["sha256"]
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(PitchsideError):
        inputs.restore(token, apply=True)
    assert not (c.runs[0] / "data" / c.one).exists()

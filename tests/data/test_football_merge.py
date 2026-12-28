import json

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.cli.football_merge import main
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import fingerprint_folder
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.manifest import write_split
from pitchside_ads.data.core.model import Split


def _source(root):
    rows = []
    for i, (name, game, part, alias, cls) in enumerate(
        [
            ("north", "cup-a", "train", "local", "ad"),
            ("east", "cup-b", "val", "semi", "banner"),
            ("south", "cup-c", "test", "final", "sign"),
            ("west", "cup-a", "train", "replay", "led"),
        ]
    ):
        folder = root / name
        rel = f"{part}/{alias}" if name != "west" else alias
        images = folder / "images" / rel
        images.mkdir(parents=True)
        Image.new("RGB", (40, 20), (20 * i, 0, 90)).save(images / "f.png")
        fmt = "csv"
        if i == 0:
            Image.new("RGB", (40, 20), (150, 0, 90)).save(images / "empty.png")
            Image.new("RGB", (40, 20), (180, 0, 90)).save(images / "unknown.png")
        if i == 3:
            fmt = "dota"
            labels = folder / "labelTxt" / rel
            labels.mkdir(parents=True)
            (labels / "f.txt").write_text("1 1 20 1 20 18 1 18 led 0\n", encoding="utf-8")
        else:
            (folder / "labels.csv").write_text(
                "image,label,x1,y1,x2,y2\n"
                + f"{rel}/f.png,{cls},1,1,20,18\n"
                + (f"{rel}/empty.png,,,,,\n" if i == 0 else ""),
                encoding="utf-8",
            )
        rows.append(
            {
                "id": name,
                "version": f"v{i}",
                "rights": f"permit-{i}",
                "format": fmt,
                "classes": {cls: "board"},
                "games": {alias: {"match": game, "broadcast": name}},
            }
        )
    spec = {
        "schema": "football-merge-v1",
        "classes": ["board"],
        "matches": {"cup-a": "train", "cup-b": "val", "cup-c": "test"},
        "sources": rows,
    }
    write_json(root / "merge.json", spec)
    return spec


def _read(root):
    return READERS.get("football_merge")(root)


def test_registered_merge_and_verification(tmp_path):
    root = tmp_path / "sources"
    _source(root)
    before = fingerprint_folder(root)
    result = _read(root)
    assert len(result.samples) == 6
    assert result.audit["classes"] == {"board": 4}
    assert sum(v["mapped_counts"]["board"] for v in result.audit["sources"].values()) == 4
    assert result.audit["sources"]["north"]["raw_counts"] == {"ad": 1}
    assert result.audit["sources"]["north"]["version"] == "v0"
    assert result.audit["samples"]["train/cup-a/west/replay/f.png"]["broadcast"] == "west"
    assert {x.status for x in result.samples} == {"labeled", "no_objects", "unlabeled"}
    assert {x.id.split("/")[0] for x in result.samples if x.id.split("/")[1] == "cup-a"} == {
        "train"
    }
    assert next(x for x in result.samples if "replay" in x.id).objects[0].polygons
    parts = {x.id: x.id.split("/")[0] for x in result.samples}
    plan = Split("preset", {}, parts)
    split = tmp_path / "split.json"
    write_split(split, plan)
    audit = tmp_path / "audit.json"
    run = CliRunner().invoke(main, [str(root), "--audit", str(audit), "--split", str(split)])
    assert run.exit_code == 0, run.output
    assert json.loads(audit.read_text(encoding="utf-8"))["verified_split_fingerprint"]
    with pytest.raises(PitchsideError, match="覆盖"):
        result.save_audit(audit)
    with pytest.raises(PitchsideError, match="目录之外"):
        result.save_audit(root / "new.json")
    assert before == fingerprint_folder(root)
    parts[next(iter(parts))] = "train" if next(iter(parts.values())) != "train" else "test"
    with pytest.raises(PitchsideError, match="逐项"):
        result.save_audit(tmp_path / "wrong.json", split=plan)
    assert not (tmp_path / "wrong.json").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "pixel_copy",
        "missing",
        "reassign",
        "unknown",
        "cycle",
        "reserved",
        "same_source",
        "version",
        "missing_label",
        "unlisted",
        "path",
        "extra",
    ],
)
def test_merge_rejects_inconsistent_source(tmp_path, fault):
    spec = _source(tmp_path)
    first = spec["sources"][0]
    if fault == "duplicate":
        body = json.dumps(spec).replace('"ad": "board"', '"ad":"board","ad":"board"')
        (tmp_path / "merge.json").write_text(body, encoding="utf-8")
    elif fault == "pixel_copy":
        with Image.open(tmp_path / "north/images/train/local/f.png") as im:
            im.save(tmp_path / "east/images/val/semi/f.png", compress_level=0)
    elif fault == "missing":
        first["classes"] = {}
    elif fault == "reassign":
        first["games"]["local"]["match"] = "cup-b"
    elif fault == "unknown":
        first["classes"]["ad"] = "unknown"
    elif fault == "cycle":
        first["format"] = "football_merge"
    elif fault == "reserved":
        spec["matches"]["train"] = "train"
    elif fault == "same_source":
        spec["sources"].append(first)
    elif fault == "version":
        first["version"] = " "
    elif fault == "unlisted":
        spec["matches"]["cup-d"] = "test"
    elif fault == "path":
        first["id"] = "../test"
    elif fault == "extra":
        (tmp_path / "unlisted").mkdir()
    if fault != "duplicate":
        write_json(tmp_path / "merge.json", spec)
    with pytest.raises(PitchsideError):
        READERS.get("football_merge")(
            tmp_path, missing_label="no_objects" if fault == "missing_label" else "unlabeled"
        )

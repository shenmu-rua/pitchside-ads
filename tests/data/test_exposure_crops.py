"""ExposureEngine 裁剪必须只含完整原生旋转框，并且可以逐点回映。"""

from pathlib import Path

import pytest
from click import ClickException
from PIL import Image

from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.split.registry import SPLITTERS


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import import_exposure as importer

    matches = {"train": ["100"], "val": ["200"], "test": ["300"]}
    src = tmp_path / "in"
    (src / "train/images").mkdir(parents=True)
    (src / "train/labels").mkdir()
    crops = []
    for i, match in enumerate(("100", "200", "300")):
        stem = f"{match}_000001"
        Image.new("RGB", (100, 100), color=(30 * i, 60, 100)).save(src / f"train/images/{stem}.jpg")
        (src / f"train/labels/{stem}.txt").write_text(
            "12 0.2 0.3 0.4 0.2 0.5 0.4 0.3 0.5\n23 0.7 0.7 0.9 0.7 0.9 0.9 0.7 0.9\n",
            encoding="utf8",
        )
        crops.append({"stem": stem, "crop": [15, 10, 65, 60], "count": 1})
    hashes = {p.relative_to(src).as_posix(): hash_file(p) for p in src.rglob("*") if p.is_file()}
    plan = {"matches": matches, "crops": crops, "source_fp": fingerprint_of(hashes)}
    return importer, src, plan, tmp_path / "output"


def test_crops_roundtrip_and_freeze(source):
    pytest.importorskip("cv2")
    importer, src, plan, dest = source
    importer.build(src, plan, dest)
    samples = READERS.get("yolo")(dest).samples
    assert len(samples) == 3
    assert {sid.split("/")[1]: part for sid, part in SPLITTERS.get("preset")(samples).items()} == {
        "100": "train",
        "200": "val",
        "300": "test",
    }
    frames = {row["id"]: row for row in read_json(dest / "source.json")["frames"]}
    for sample in samples:
        row = frames[sample.id]
        assert row["scale"] == 1 and row["source_size"] == [100, 100]
        assert (sample.width, sample.height) == (50, 50)
        (obj,) = sample.objects
        assert obj.cls == "logo" and row["objects"][0]["brand_id"] == 12
        restored = [v + row["crop_xyxy"][i % 2] for i, v in enumerate(obj.polygons[0])]
        assert restored == pytest.approx([20, 30, 40, 20, 50, 40, 30, 50])


def test_reject_mixed_matches_or_changed_inputs(source):
    importer, src, plan, dest = source
    plan["matches"]["val"].append("100")
    with pytest.raises(ClickException, match="比赛重复"):
        importer.build(src, plan, dest)
    plan["matches"]["val"].pop()
    (src / "train/labels/200_000001.txt").write_text("", encoding="utf8")
    with pytest.raises(ClickException, match="摘要"):
        importer.build(src, plan, dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    ("crop", "msg"),
    [([-1, 0, 60, 60], "越界"), ([25, 10, 65, 60], "截断"), ([0, 0, 99, 99], "标志数")],
)
def test_reject_unsafe_crops(source, crop, msg):
    pytest.importorskip("cv2")
    importer, src, plan, dest = source
    plan["crops"][0]["crop"] = crop
    with pytest.raises(ClickException, match=msg):
        importer.build(src, plan, dest)

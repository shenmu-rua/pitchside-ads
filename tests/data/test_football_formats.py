"""足球标注交换只使用现场生成的图片和标注。"""

from __future__ import annotations

import json

import pytest

from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj, Sample


def test_csv_matches_voc(demo_dataset, tmp_path):
    images, samples = demo_dataset
    for fmt in ("voc", "csv"):
        target = tmp_path / fmt
        assert not WRITERS.get(fmt)(samples, target, classes=("head", "helmet"), images=images)
    assert (
        READERS.get("csv")(tmp_path / "csv").samples
        == READERS.get("voc")(tmp_path / "voc").samples
        == samples
    )
    assert (tmp_path / "csv" / "boxes.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_csv_chinese_quotes_and_flags(tmp_path, make_image):
    original = make_image(tmp_path / "raw" / "一,二.jpg")
    obj = Obj(
        '甲,"乙"',
        Box(1.234, 2, 8, 9),
        difficult=True,
        crowd=True,
        polygons=((1.23, 2, 8, 2, 8, 9, 1.23, 9),),
    )
    src = Sample(original.name, 64, 48, "labeled", (obj,))
    out = tmp_path / "out"
    notes = WRITERS.get("csv")([src], out, classes=(obj.cls,), images=original.parent)
    assert len(notes) == 1 and "轮廓" in notes[0]
    [sample] = READERS.get("csv")(out).samples
    assert sample.objects == (Obj(obj.cls, obj.box, difficult=True, crowd=True),)


@pytest.mark.parametrize(
    "row",
    [
        "x.png,board,nan,0,4,3",
        "x.png,board,1,0,inf,3",
        "x.png,board,1,0,1.001,3",
        "x.png,board,1,0,3",
        "x.png,,1,0,4,3",
        "x.png,,,,,\nx.png,board,1,1,2,2",
        "x.png,board,1,1,2,2\nx.png,,,,,",
        "../x.png,board,1,1,2,2",
        'x.png,"board,1,1,2,2',
    ],
)
def test_bad_csv_rejected(row, tmp_path, make_image):
    make_image(tmp_path / "x.png")
    (tmp_path / "boxes.csv").write_text("image,label,x1,y1,x2,y2\n" + row, encoding="utf-8")
    with pytest.raises(AnnotationError):
        READERS.get("csv")(tmp_path)


def test_csv_duplicate_basenames_require_paths(tmp_path, make_image):
    for folder in ("match-a", "match-b"):
        make_image(tmp_path / folder / "x.png")
    path = tmp_path / "boxes.csv"
    path.write_text("image,label,x1,y1,x2,y2\nx.png,,,,,\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match="重名"):
        READERS.get("csv")(tmp_path)
    path.write_text("image,label,x1,y1,x2,y2\nmatch-b\\x.png,,,,,\n", encoding="utf-8")
    assert [s.status for s in READERS.get("csv")(tmp_path).samples] == ["unlabeled", "no_objects"]


@pytest.mark.parametrize("label", ["=1+1", " @SUM(A1)", "\tfoo"])
def test_csv_rejects_formula(tmp_path, make_image, label):
    make_image(tmp_path / "x.png")
    s = Sample("x.png", 64, 48, "labeled", (Obj(label, Box(1, 2, 3, 4)),))
    with pytest.raises(AnnotationError, match="公式"):
        WRITERS.get("csv")([s], tmp_path / "out", images=tmp_path, classes=(label,))


def test_raw_dota_preserves_native_vertices_and_group_paths(tmp_path, make_image):
    raw = tmp_path / "raw"
    for match in ("a", "b"):
        make_image(raw / "images" / match / "x.jpg")
        path = raw / "labelTxt" / match / "x.txt"
        path.parent.mkdir(parents=True)
        path.write_text(
            "imagesource:sim\ngsd:null\n2 3 20.25 5 19 12 1 10 board 1\n1 1 2 1 2 2 1 2 logo 0\n",
            encoding="utf-8-sig",
        )
    src = READERS.get("dota")(raw)
    assert src.samples[0].objects[0] == Obj(
        "board", Box(1, 3, 20.25, 12), difficult=True, polygons=((2, 3, 20.25, 5, 19, 12, 1, 10),)
    )
    assert src.samples[0].objects[1].polygons
    target = tmp_path / "round"
    assert not WRITERS.get("dota")(
        src.samples, target, classes=("board", "logo"), images=src.images, task="obb"
    )
    assert READERS.get("dota")(target).samples == src.samples


@pytest.mark.parametrize(
    "line",
    [
        "0 0 1 1 1 0 0 1 board 0",
        "0 0 1 0 1 1 1 1 board 0",
        "0 0 inf 0 1 1 0 1 board 0",
        "0 0 1 0 1 1 0 1 board 2",
        "0 0 1 0 1 1 0 1 board",
        "0 0 1 0 0.2 0.2 0 1 board 1",
    ],
)
def test_invalid_dota_stops(tmp_path, make_image, line):
    make_image(tmp_path / "x.png")
    (tmp_path / "x.txt").write_text(line, encoding="utf-8")
    with pytest.raises(AnnotationError):
        READERS.get("dota")(tmp_path)


def test_dota_stale_metadata_stops(demo_dataset, tmp_path):
    images, samples = demo_dataset
    target = tmp_path / "out"
    WRITERS.get("dota")(samples, target, classes=("head", "helmet"), images=images)
    txt = target / "labelTxt" / "site01" / "cam1_0001.txt"
    txt.write_text(txt.read_text(encoding="utf-8").replace("head", "helmet"), encoding="utf-8")
    with pytest.raises(AnnotationError, match="索引"):
        READERS.get("dota")(target)


def _rectangle():
    return {
        "type": "rectanglelabels",
        "original_width": 100,
        "original_height": 50,
        "value": {"rectanglelabels": ["logo"], "x": 30, "y": 10, "width": 20, "height": 20},
    }


def _annotation(key=1, **kwargs):
    return {
        "id": key,
        "completed_by": {"id": 17, "email": "never-copy@example.invalid"},
        "created_at": "2026-01-02T03:04:05Z",
        "result": [_rectangle()],
        **kwargs,
    }


def _export(tmp_path, annotations):
    write_json(
        tmp_path / "tasks.json",
        [
            {
                "data": {"image": "/data/local-files/?d=images%2Fx.png"},
                "annotations": annotations,
                "predictions": [_annotation(99)],
            }
        ],
    )


def test_studio_requires_decision_and_saves_minimal_provenance(tmp_path, make_image):
    make_image(tmp_path / "x.png", size=(100, 50))
    _export(
        tmp_path, [_annotation(), _annotation(2, result=[]), _annotation(3, was_cancelled=True)]
    )
    read = READERS.get("label_studio")
    with pytest.raises(AnnotationError, match="歧义"):
        read(tmp_path)
    path = tmp_path / "label-studio-selection.json"
    for key in (3, 99, 4):
        write_json(path, {"x.png": key})
        with pytest.raises(AnnotationError, match="不存在"):
            read(tmp_path)
    write_json(path, {"x.png": 2})
    source = read(tmp_path)
    assert source.samples[0].status == "no_objects"
    source.save_decisions(tmp_path / "audit.json")
    audit = read_json(tmp_path / "audit.json")
    choice = audit["choices"]["x.png"]
    assert (
        choice["completed_by"] == "17"
        and choice["annotation_id"] == "2"
        and choice["reason"] == "explicit"
    )
    assert choice["candidates"] == ["1", "2"] and choice["created_at"] == "2026-01-02T03:04:05Z"
    assert "never-copy" not in json.dumps(audit)
    path.write_text('{"x.png":1,"x.png":2}', encoding="utf-8")
    with pytest.raises(AnnotationError, match="重复"):
        read(tmp_path)


def test_studio_unique_truth_rotation_and_exif(tmp_path, make_image):
    make_image(tmp_path / "x.png", size=(100, 50), orientation=6)
    rectangle = _rectangle()
    rectangle["value"]["rotation"] = 90
    result = [
        rectangle,
        {
            "type": "polygonlabels",
            "original_width": 100,
            "original_height": 50,
            "value": {
                "points": [[10, 10], [20, 10], [20, 20], [10, 20]],
                "polygonlabels": ["board"],
            },
        },
    ]
    _export(tmp_path, [_annotation(), _annotation(8, ground_truth=True, result=result)])
    source = READERS.get("label_studio")(tmp_path)
    assert source.decisions["x.png"]["reason"] == "ground_truth"
    [s] = source.samples
    assert (s.width, s.height) == (50, 100)
    a, b = s.objects
    assert a.box == Box(25, 20, 45, 30) and a.polygons == ((45, 30, 25, 30, 25, 20, 45, 20),)
    assert b.box == Box(40, 10, 45, 20) and b.polygons


def test_studio_unsubmitted_is_never_a_negative(tmp_path, make_image):
    make_image(tmp_path / "x.png", size=(100, 50))
    _export(tmp_path, [_annotation(was_cancelled=True)])
    read = READERS.get("label_studio")
    assert read(tmp_path).samples[0].status == "unlabeled"
    with pytest.raises(AnnotationError, match="unlabeled"):
        read(tmp_path, missing_label="no_objects")
    _export(tmp_path, [_annotation()])
    assert read(tmp_path).samples[0].objects == (Obj("logo", Box(30, 5, 50, 15)),)


@pytest.mark.parametrize(
    "changes",
    [
        {"result": None},
        {"result": [{}]},
        {"created_at": "bad"},
        {"completed_by": None},
        {"ground_truth": "false"},
        {"result": [{**_rectangle(), "image_rotation": 90}]},
        {"result": [{**_rectangle(), "original_width": 44}]},
    ],
)
def test_studio_bad_records_do_not_become_empty_truth(tmp_path, make_image, changes):
    make_image(tmp_path / "x.png", size=(100, 50))
    _export(tmp_path, [_annotation(**changes)])
    with pytest.raises(AnnotationError):
        READERS.get("label_studio")(tmp_path)

"""帧与帧源：图片、文件夹只依赖 Pillow；逐帧产出，不一次读完；打不开时说清原因。"""

import pytest
from PIL import Image

from pitchside_ads.infer.frames import FRAME_SOURCES, FrameSourceError


def save(path, size=(64, 48), orientation=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, "gray")
    if orientation:
        exif = Image.Exif()
        exif[0x0112] = orientation
        image.save(path, exif=exif)
    else:
        image.save(path)
    return path


def test_image_source_yields_one_frame_in_display_orientation(workspace):
    """一张竖拍的照片（EXIF 方向 6）：交付的帧已经转正，宽高对调；相对路径相对工作区。"""
    save(workspace / "pics" / "a.jpg", orientation=6)
    [frame] = list(FRAME_SOURCES.get("image")(path="pics/a.jpg"))
    assert frame.image.size == (48, 64) and frame.image.mode == "RGB"
    assert (frame.index, frame.timestamp, frame.source, frame.path) == (
        0,
        0.0,
        "pics/a.jpg",
        workspace / "pics" / "a.jpg",
    )


def test_folder_source_is_sorted_lazy_and_limited(workspace):
    """文件夹：含子文件夹，按相对路径排序；不是图片的文件跳过；可以只读前几张；是生成器，用多少读多少。"""
    for name in ("b.jpg", "a.png", "sub/c.jpg"):
        save(workspace / "pics" / name)
    (workspace / "pics" / "notes.txt").write_text("不是图片", encoding="utf-8")
    frames = FRAME_SOURCES.get("folder")(path="pics")
    first = next(frames)
    assert (first.index, first.source) == (0, "a.png")
    assert [f.source for f in FRAME_SOURCES.get("folder")(path="pics")] == [
        "a.png",
        "b.jpg",
        "sub/c.jpg",
    ]
    assert len(list(FRAME_SOURCES.get("folder")(path="pics", limit=2))) == 2


def test_sources_explain_what_is_missing(workspace):
    """找不到文件、文件夹里没有图片：说清楚。"""
    with pytest.raises(FrameSourceError, match="找不到图片"):
        next(FRAME_SOURCES.get("image")(path="nothing.jpg"))
    (workspace / "empty").mkdir()
    with pytest.raises(FrameSourceError, match="没有图片"):
        next(FRAME_SOURCES.get("folder")(path="empty"))

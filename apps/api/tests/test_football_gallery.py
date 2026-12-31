"""An uploaded logo archive can only contribute validated job-local PNGs."""

import hashlib
import io
import json
from zipfile import ZipFile

import pytest
from PIL import Image

from pitchside_api.errors import ApiError
from pitchside_api.football_gallery import import_gallery


def package(filename="sample.png", brand="Example", digest=None):
    pixels = io.BytesIO()
    image = Image.new("RGB", (48, 24), "white")
    image.paste("black", (12, 4, 30, 20))
    image.save(pixels, "PNG")
    raw = pixels.getvalue()
    item = dict(brand=brand, filename=filename, sha256=digest or hashlib.sha256(raw).hexdigest())
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("gallery/gallery.json", json.dumps({"items": [item]}))
        archive.writestr("gallery/" + filename, raw)
    return data


def test_archive_isolated_and_pinned():
    pytest.importorskip("cv2")
    digest, files = import_gallery(package())
    assert set(files) == {"gallery.json", "sample.png"}
    assert digest == hashlib.sha256(files["gallery.json"]).hexdigest()
    assert digest != import_gallery(package(brand="Second"))[0]


@pytest.mark.parametrize(
    "fields", [{"filename": "../outside.png"}, {"brand": "FIFA"}, {"digest": "0" * 64}]
)
def test_archive_rejects_unusable_input(fields):
    pytest.importorskip("cv2")
    with pytest.raises(ApiError):
        import_gallery(package(**fields))

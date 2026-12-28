"""受控输入只用内存样例，不读取外部文件或连接网络。"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from pitchside_api.config import MB
from pitchside_api.errors import ApiError
from pitchside_api.football_inputs import job_dir, local, source_file, stream_presets, upload


def test_image_digest_and_refusal_after_change(tmp_path):
    data = BytesIO()
    Image.new("RGB", (20, 10)).save(data, format="JPEG")
    payload = data.getvalue()
    folder = job_dir(tmp_path, "a" * 32)
    folder.mkdir(parents=True)
    with upload(tmp_path, BytesIO(payload), "画面.JPEG", len(payload)) as asset:
        assert asset.receipt() == {
            "suffix": ".jpeg",
            "sha256": sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
        assert asset.kind == "image"
        path = asset.path.rename(folder / "source.jpeg")
    assert source_file(folder, asset.receipt()) == path
    path.write_bytes(b"x" * len(payload))
    with pytest.raises(ApiError, match="摘要"):
        source_file(folder, asset.receipt())
    with pytest.raises(ApiError):
        source_file(folder, {"suffix": "../escape"})


class _Chunks(BytesIO):
    def read(self, size=-1):
        assert 0 < size <= MB
        return super().read(min(size, 9_973))


def test_bounded_reads_minimal_container_and_no_persistent_name(tmp_path):
    payload = b"RIFF\0\0\0\0AVI " + b"x" * (MB + 17)
    with upload(tmp_path, _Chunks(payload), "password=private.avi", len(payload)) as asset:
        assert asset.kind == "file" and asset.path.name == "source.avi"
        assert asset.digest == sha256(payload).hexdigest()
        assert "private" not in repr(asset)
    assert not list(tmp_path.iterdir())
    src = _Chunks(payload)
    with pytest.raises(ApiError) as exc, upload(tmp_path, src, "a.avi", MB):
        pytest.fail()
    assert exc.value.status == 413 and src.tell() == MB + 1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "name",
    [
        "x.m3u8",
        "x.mp4",
        "x.avi",
        "x.jpg",
        "x.png",
        "a/b.jpg",
        r"..\x.png",
        "x.avi:ads",
        "http://example.invalid/x.mp4",
        "x.webm\x00",
        "",
    ],
)
def test_unsafe_upload_never_published(tmp_path, name):
    with pytest.raises(ApiError), upload(tmp_path, BytesIO(b"#EXTM3U\n"), name, MB):
        pytest.fail()
    assert not list(tmp_path.iterdir())


def test_bad_stream_reader_does_not_disclose_error(tmp_path):
    class Broken:
        def read(self, size):
            raise RuntimeError("private")

    with pytest.raises(ApiError) as error, upload(tmp_path, Broken(), "x.mp4", MB):
        pytest.fail()
    assert "private" not in str(error.value) and error.value.__suppress_context__
    assert not list(tmp_path.iterdir())


def test_alias_only_and_no_credentials(monkeypatch):
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_STREAMS", '{"pitch":"rtsp://example.invalid/live"}')
    result = stream_presets(None)
    assert list(result) == ["pitch"] and "example.invalid" not in repr(result)
    assert stream_presets({}) == {}
    for raw in (
        '{"pitch":"rtsp://example.invalid/live?token=private"}',
        '{"pitch":"rtsp://user:private@example.invalid/live"}',
        '{"bad/path":"https://example.invalid/live"}',
        '{"pitch":"https://example.invalid/1","pitch":"https://example.invalid/2"}',
        '["private"]',
        "broken private",
    ):
        monkeypatch.setenv("PITCHSIDE_FOOTBALL_STREAMS", raw)
        with pytest.raises(ApiError) as error:
            stream_presets(None)
        assert error.value.status == 503 and "private" not in str(error.value)


def test_reject_paths_even_before_file_exists(tmp_path):
    for name in ("../file", "A" * 32, "x", "..", "a" * 31):
        with pytest.raises(ApiError):
            job_dir(tmp_path, name)
    with pytest.raises(ApiError):
        local(tmp_path / ".." / "escape")
    with pytest.raises(ApiError):
        local(Path("//host/volume/media"))


def test_hardlinked_source_is_not_a_local_upload(tmp_path):
    owner = tmp_path / "owner"
    owner.write_bytes(b"x")
    try:
        (tmp_path / "source.jpg").hardlink_to(owner)
    except OSError:
        pytest.skip("当前文件系统不支持硬链接")
    with pytest.raises(ApiError, match="硬链接"):
        source_file(tmp_path, {"suffix": ".jpg", "sha256": sha256(b"x").hexdigest(), "bytes": 1})

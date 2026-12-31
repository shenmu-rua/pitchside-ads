"""Job-local commercial template import. Never extract archive paths."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES
from pitchside_api.errors import ApiError


def materialize(files: dict[str, bytes], folder: Path) -> Path:
    for name, data in files.items():
        with (folder / name).open("xb") as handle:
            handle.write(data)
    return folder / "gallery.json"


def import_gallery(stream) -> tuple[str, dict[str, bytes]]:
    try:
        stream.seek(0, 2)
        if stream.tell() > 16 * 1024 * 1024:
            raise ValueError
        with ZipFile(stream) as archive:
            paths = archive.namelist()
            manifests = [p for p in paths if p in ("gallery.json", "gallery/gallery.json")]
            if len(manifests) != 1 or len(paths) > 132 or len(set(paths)) != len(paths):
                raise ValueError
            prefix = manifests[0].removesuffix("gallery.json")

            def read(name):
                info = archive.getinfo(prefix + name)
                if info.file_size > 1_000_000 or info.compress_type not in (0, 8):
                    raise ValueError
                return archive.read(info)

            raw = read("gallery.json")
            files = {"gallery.json": raw}
            items = json.loads(raw)["items"]
            if not isinstance(items, list) or not 1 <= len(items) <= 128:
                raise ValueError
            for item in items:
                name = item["filename"]
                if (
                    not re.fullmatch(r"[\w.-]{1,120}\.png", name)
                    or Path(name).is_reserved()
                    or name in files
                ):
                    raise ValueError
                files[name] = read(name)
                if sum(map(len, files.values())) > 16 * 1024 * 1024:
                    raise ValueError
        digest = hashlib.sha256(raw).hexdigest()
        with TemporaryDirectory() as folder:
            STAGES.get("board-logos")(
                marks_file=str(materialize(files, Path(folder))), marks_sha256=digest
            )
        return digest, files
    except (
        ConfigError,
        BadZipFile,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        RecursionError,
    ) as exc:
        raise ApiError(
            422, "品牌图库无效，请检查 gallery.json、PNG 尺寸、摘要及压缩包大小"
        ) from exc

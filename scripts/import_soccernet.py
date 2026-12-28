"""校验并导入 SoccerNet/BannerReplacement 的公开三份压缩包，拒绝覆盖原始数据。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import click

from pitchside_ads.common.errors import FileFormatError
from pitchside_ads.common.fileio import atomic_write_bytes, read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import raw_source_dir

REVISION = "9a427d4fd1c8f31ac62468326bd8318eafcf3811"
ARCHIVES = {
    "train": "3b5ea0d1d16d5fd04613db14060a318af9940e0d70f625c961035cac2e7337de",
    "valid": "a6f9b400047bce007ea00a02a85403e9313e39048dc910cf433b57b44c5af333",
    "test": "1149d5affc9df914d2aab7764195d7e932d402dea1b0b0672b489eaf2aaf8189",
}
FRAMES_PER_SPLIT = 100


def _source() -> dict:
    return {
        "source": "https://huggingface.co/datasets/SoccerNet/BannerReplacement",
        "revision": REVISION,
        "sha256": ARCHIVES,
        "purpose": "Local academic research",
        "split": "Official match-disjoint partitions. Individual broadcast IDs unavailable.",
    }


def _process(archives: Path, root: Path, *, verify: bool) -> None:
    """只按白名单读取已确认来源的 ZIP，核对时禁止改写原始文件。"""
    expected = {"source.json"}
    for part, digest in ARCHIVES.items():
        archive = archives / f"{part}.zip"
        if not archive.is_file():
            raise click.ClickException(f"缺少压缩包 {archive}")
        if hash_file(archive) != digest:
            raise click.ClickException(f"{archive.name} 与发布版本的 SHA-256 不符")
        with ZipFile(archive) as z:
            for folder in ("images", "labels"):
                for i in range(FRAMES_PER_SPLIT):
                    name = f"{i:03d}.png"
                    relative = f"{folder}/{part}/{name}"
                    expected.add(relative)
                    data = z.read(f"{folder}/{name}")
                    path = root / relative
                    if verify:
                        if not path.is_file() or path.read_bytes() != data:
                            raise click.ClickException(f"原始文件缺失或与压缩包不符：{relative}")
                    else:
                        atomic_write_bytes(path, data)
        click.echo(f"{part} 已核对 {FRAMES_PER_SPLIT} 对图片和掩膜")
    if not verify:
        write_json(root / "source.json", _source())
        return
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != expected:
        raise click.ClickException(f"原始文件清单不符：{sorted(expected ^ actual)[0]}")
    if read_json(root / "source.json") != _source():
        raise click.ClickException("source.json 与发布来源不符")


@click.command()
@click.argument("archives", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--verify", is_flag=True, help="只读比对现有原始目录与三份压缩包。")
def main(archives: Path, verify: bool) -> None:
    """离线导入 ARCHIVES 中的 train.zip、valid.zip 和 test.zip。"""
    dest = raw_source_dir("football-board-sn")
    try:
        if verify:
            if not dest.is_dir():
                raise click.ClickException(f"尚未导入原始数据：{dest}")
            _process(archives, dest, verify=True)
            click.echo("原始数据与发布版本一致")
            return
        if dest.exists() or dest.is_symlink():
            raise click.ClickException(f"原始目录已存在，停止导入：{dest}。可用 --verify 核对")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            root = Path(temp) / dest.name
            _process(archives, root, verify=False)
            root.rename(dest)
        click.echo(f"已导入 {dest}")
    except (OSError, BadZipFile, KeyError, FileFormatError, UnicodeError) as exc:
        raise click.ClickException(f"无法处理 SoccerNet 数据：{exc}") from exc


if __name__ == "__main__":
    main()

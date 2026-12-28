"""按比赛登记合并多个只读来源。保留原始分区、类别映射及像素级证据。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

from PIL import Image, ImageOps

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of
from pitchside_ads.common.naming import check_name
from pitchside_ads.data.convert.exchange import check_export
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.fingerprints import dataset_fingerprint, split_fingerprint
from pitchside_ads.data.core.model import PARTS, SourceData, Split
from pitchside_ads.data.core.origin import source_part


@dataclass(frozen=True)
class MergeResult(SourceData):
    audit: dict = field(default_factory=dict)

    def save_audit(self, path: Path, *, split: Split | None = None) -> None:
        """仅在新路径发布审计。给定发布划分时逐项核对，不允许重新分配同一张图。"""
        path = Path(path)
        if (
            path.exists()
            or path.is_symlink()
            or path.resolve().is_relative_to(self.images.resolve())
        ):
            raise ConfigError("审计文件须位于原始目录之外，且不能覆盖已有路径")
        result = dict(self.audit)
        if split is not None:
            assigned = {k: row["split"] for k, row in result["samples"].items()}
            if split.assignment != assigned:
                raise ConfigError("发布样本和分区必须与登记逐项完全一致")
            result["verified_split_fingerprint"] = split_fingerprint(split)
        write_json(path, result)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ConfigError("合并清单有重复字段")
    return result


def _text(value):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ConfigError("类别、版本、权属或标识缺失或含首尾空白")
    return value


def _folder(name):
    check_name(_text(name))
    if source_part(name + "/f.jpg") is not None:
        raise ConfigError("来源和比赛编号不能使用分区名称")
    return name


def _spec(root):
    try:
        data = json.loads(
            (root / "merge.json").read_text(encoding="utf-8-sig"), object_pairs_hook=_unique
        )
    except (ValueError, OSError):
        raise ConfigError("需要有效的 merge.json") from None
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "sources", "matches", "classes"}
        or data["schema"] != "football-merge-v1"
    ):
        raise ConfigError("缺少有效的 football-merge-v1 清单")
    classes, parts, sources = data["classes"], data["matches"], data["sources"]
    if (
        not isinstance(classes, list)
        or not classes
        or len({_text(v).casefold() for v in classes}) != len(classes)
    ):
        raise ConfigError("classes 须为非空无重复类别表")
    if not isinstance(parts, dict) or set(map(_text, parts.values())) != set(PARTS):
        raise ConfigError("必须登记相互独立的 train、val、test 比赛")
    for match in parts:
        _folder(match)
    if not isinstance(sources, list) or not sources:
        raise ConfigError("没有来源")
    ids = set()
    for item in sources:
        if not isinstance(item, dict) or set(item) != {
            "id",
            "version",
            "rights",
            "format",
            "classes",
            "games",
        }:
            raise ConfigError("来源应有 id、版本、权属、格式、类别和比赛映射")
        name = _folder(item["id"])
        if name in ids or _text(item["format"]) == "football_merge":
            raise ConfigError("来源重复或递归合并")
        ids.add(name)
        _text(item["version"])
        _text(item["rights"])
        if not isinstance(item["classes"], dict) or any(
            _text(v) not in classes or not _text(k) for k, v in item["classes"].items()
        ):
            raise ConfigError("来源类别映射的目标未登记")
        games = item["games"]
        if (
            not isinstance(games, dict)
            or not games
            or len({g.casefold() for g in games}) != len(games)
        ):
            raise ConfigError("比赛映射缺失或大小写冲突")
        for alias, game in games.items():
            if (
                not isinstance(game, dict)
                or set(game) != {"match", "broadcast"}
                or _text(game["match"]) not in parts
            ):
                raise ConfigError("比赛未登记或缺少播出版本")
            _text(game["broadcast"])
            _text(alias)
    if {path.name for path in root.iterdir()} != ids | {"merge.json"}:
        raise ConfigError("实际来源目录与登记不一致")
    return data


def _mapped(sample, source, parts):
    pieces = sample.id.split("/")
    original = source_part(sample.id)
    if original:
        if (
            original != source_part(pieces[0] + "/x")
            or source_part("/".join(pieces[1:])) is not None
        ):
            raise ConfigError(f"{sample.id} 的历史分区不唯一或位于内部目录")
        pieces = pieces[1:]
    if len(pieces) < 2 or pieces[0] not in source["games"]:
        raise ConfigError(f"{sample.id} 缺少本地比赛登记")
    game = source["games"][pieces[0]]
    match = game["match"]
    part = parts[match]
    if original and original != part:
        raise ConfigError(f"{sample.id} 与比赛 {match} 的历史分区冲突")
    new_id = "/".join((part, match, source["id"], *pieces))
    mapped = []
    for obj in sample.objects:
        if obj.cls not in source["classes"]:
            raise ConfigError(f"{sample.id} 的类别 {obj.cls} 未映射")
        mapped.append(replace(obj, cls=source["classes"][obj.cls]))
    return replace(sample, id=new_id, objects=tuple(mapped)), pieces[0], game, part


def _pixels(path, sample):
    try:
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            if rgb.size != (sample.width, sample.height):
                raise ConfigError("图片显示尺寸与清单不符")
            digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
            digest.update(rgb.tobytes())
            return digest.hexdigest()
    except (OSError, Image.DecompressionBombError):
        raise ConfigError(f"无法解码图片 {sample.id}") from None


def _local(root):
    if (
        root.as_posix().startswith("//")
        or not root.is_dir()
        or root.is_symlink()
        or root.is_junction()
    ):
        raise ConfigError("合并仅支持独立本机目录")
    for folder, dirs, files in root.walk():
        for name in (*dirs, *files):
            path = folder / name
            if path.is_symlink() or path.is_junction():
                raise ConfigError("来源不能包含链接或目录联接")


@READERS.register("football_merge", description="按比赛锁定多来源原始划分，映射类别并审计重复图")
def read_football_merge(src: Path, *, missing_label: str = "unlabeled") -> MergeResult:
    if missing_label != "unlabeled":
        raise ConfigError("缺失标注不能自动成为负样本")
    root = Path(src)
    _local(root)
    spec = _spec(root)
    samples, files, evidence, sources = [], {}, {}, {}
    seen, used = {}, set()
    total = Counter(dict.fromkeys(spec["classes"], 0))
    for source in spec["sources"]:
        name = source["id"]
        folder = root / name
        if not folder.is_dir():
            raise ConfigError("登记的来源须为目录")
        before = fingerprint_folder(folder)
        loaded = READERS.get(source["format"])(folder, missing_label="unlabeled")
        raw, mapped = Counter(), Counter()
        aliases = set()
        for row in loaded.samples:
            sample, alias, game, part = _mapped(row, source, spec["matches"])
            aliases.add(alias)
            used.add(game["match"])
            path = loaded.files[row.id] if loaded.files is not None else loaded.images / row.id
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ConfigError("读取器返回了来源目录之外的图片")
            sha = _pixels(path, row)
            if sha in seen:
                raise ConfigError(f"像素重复，须先裁决 {sample.id} 与 {seen[sha]}")
            seen[sha] = sample.id
            raw.update(o.cls for o in row.objects)
            mapped.update(o.cls for o in sample.objects)
            files[sample.id] = path
            evidence[sample.id] = {
                "source": name,
                "local_id": row.id,
                "match": game["match"],
                "broadcast": game["broadcast"],
                "split": part,
                "pixels_sha256": sha,
            }
            samples.append(sample)
        if aliases != set(source["games"]):
            raise ConfigError(f"{name} 的比赛映射与实际目录不一致")
        if before != fingerprint_folder(folder):
            raise ConfigError(f"{name} 在读取期间改变")
        expected = Counter()
        for key, n in raw.items():
            expected[source["classes"][key]] += n
        if expected != mapped:
            raise ConfigError("来源映射前后计数不一致")
        total.update(expected)
        sources[name] = {
            **source,
            "raw_fingerprint": before,
            "raw_counts": dict(raw),
            "mapped_counts": dict(mapped),
            "images": len(loaded.samples),
        }
    if used != set(spec["matches"]) or spec != _spec(root):
        raise ConfigError("登记比赛未全部出现或清单在读取期间改变")
    samples.sort(key=lambda x: x.id)
    check_export(samples, tuple(spec["classes"]))
    if Counter(o.cls for s in samples for o in s.objects) != total:
        raise ConfigError("合并后各类别数量不守恒")
    audit = {
        "schema": "football-merge-audit-v1",
        "config_fingerprint": fingerprint_of(spec),
        "dataset_fingerprint": dataset_fingerprint(samples),
        "sources": sources,
        "classes": dict(total),
        "matches": spec["matches"],
        "samples": evidence,
    }
    return MergeResult(root, samples, files, audit)

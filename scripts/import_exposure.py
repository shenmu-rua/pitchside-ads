"""离线构建复核过的 ExposureEngine 栏内标志试训集，保留原生四角点和回映信息。"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import atomic_write_text, read_yaml, write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import area_dir, raw_source_dir
from pitchside_ads.data.core.model import PARTS
from pitchside_ads.data.core.tasks import is_rectangle

DATASET = "football-logo-ee"
SOURCE = "https://huggingface.co/datasets/SimulaMet-HOST/ExposureEngine"
REVISION = "a652cd0df28c889535adb0dfdd4aad30652cca6b"


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise click.ClickException(message)


def _groups(plan: dict) -> dict[str, str]:
    groups = {}
    for part in PARTS:
        _require(bool(plan["matches"][part]), f"未为 {part} 指定比赛")
        for identifier in plan["matches"][part]:
            match = str(identifier)
            _require(match.isdecimal() and match not in groups, f"比赛重复或非法：{match}")
            groups[match] = part
    found = set()
    for row in plan["crops"]:
        stem = row["stem"]
        _require(re.fullmatch(r"[0-9]+_[0-9]+", stem) is not None, f"非法帧名：{stem}")
        found.add(stem.split("_")[0])
    _require(found == set(groups), "比赛清单与复核帧不匹配")
    return groups


def _inputs(src: Path, plan: dict) -> dict:
    """只使用上游 train，锁定入选图片和标签的原始字节。"""
    files = {}
    for stem in sorted({row["stem"] for row in plan["crops"]}):
        for rel in (f"train/images/{stem}.jpg", f"train/labels/{stem}.txt"):
            path = src / rel
            _require(path.is_file(), f"缺失源文件：{rel}")
            files[rel] = hash_file(path)
    _require(fingerprint_of(files) == plan["source_fp"], "源图或标注摘要不一致")
    return files


def _labels(path: Path, size: tuple[int, int], crop: list[int]) -> tuple[str, list[dict]]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise click.ClickException("核对四角点需要 infer 依赖组") from exc

    left, top, right, bottom = crop
    window = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)
    rows, trace = [], []
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        name = f"{path.name} 第 {index} 行"
        _require(len(fields) == 9 and fields[0].isdecimal(), f"{name} 需要类别和四角点")
        coords = list(map(float, fields[1:]))
        _require(all(math.isfinite(x) for x in coords), f"{name} 坐标非有限数")
        points = np.array(coords).reshape(4, 2) * size
        low, high = points.min(axis=0), points.max(axis=0)
        if (high <= crop[:2]).any() or (low >= crop[2:]).any():
            continue
        _require(is_rectangle(tuple(points.ravel())), f"{name} 不是旋转矩形")
        if (low < np.array(crop[:2]) - 1e-6).any() or (high > np.array(crop[2:]) + 1e-6).any():
            area, _ = cv2.intersectConvexConvex(points.astype(np.float32), window)
            _require(area <= 1e-4, f"{name} 被裁剪边界截断")
            continue
        relative = (points - crop[:2]) / [right - left, bottom - top]
        rows.append("0 " + " ".join(f"{v:.10f}" for v in relative.clip(0, 1).ravel()) + "\n")
        trace.append({"source_line": index, "brand_id": int(fields[0]), "corners": points.tolist()})
    return "".join(rows), trace


def build(src: Path, plan: dict, dest: Path) -> None:
    """输入来自冻结清单。一个裁剪区域内的所有完整标志都保留，原始品牌编号只进回映文件。"""
    groups = _groups(plan)
    files = _inputs(src, plan)
    frames, owners, windows = [], {}, {}
    count = Counter()
    for row in plan["crops"]:
        stem, crop = row["stem"], row["crop"]
        match = stem.split("_")[0]
        part = groups[match]
        _require(len(crop) == 4 and all(type(n) is int for n in crop), f"{stem} 裁剪坐标无效")
        x, y, right, bottom = crop
        src_image = f"train/images/{stem}.jpg"
        digest = files[src_image]
        _require(owners.setdefault(digest, stem) == stem, f"{stem} 存在重复原图")
        previous = windows.setdefault(stem, [])
        for a, b, c, d in previous:
            _require(x >= c or right <= a or y >= d or bottom <= b, f"{stem} 裁剪区域重叠")
        previous.append(crop)
        count[stem] += 1
        sid = f"{part}/{match}/{stem}_{count[stem]:02d}"
        with Image.open(src / src_image) as image:
            w, h = image.size
            _require(0 <= x < right <= w and 0 <= y < bottom <= h, f"{stem} 裁剪越界")
            _require(image.getexif().get(274, 1) == 1, f"{stem} 原始朝向不适用")
            labels, trace = _labels(src / f"train/labels/{stem}.txt", image.size, crop)
            _require(len(trace) == row["count"] > 0, f"{stem} 完整标志数与复核清单不符")
            target = dest / "images" / f"{sid}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            image.crop(tuple(crop)).convert("RGB").save(target, format="PNG")
        atomic_write_text(dest / "labels" / f"{sid}.txt", labels)
        frames.append(
            {
                "id": f"{sid}.png",
                "match": match,
                "source_image": src_image,
                "source_size": [w, h],
                "crop_xyxy": crop,
                "scale": 1,
                "objects": trace,
            }
        )
    atomic_write_text(dest / "classes.txt", "logo\n")
    write_json(
        dest / "source.json",
        {
            "source": SOURCE,
            "revision": REVISION,
            "purpose": "Local academic pilot, manually selected board crops, no brand recognition",
            "source_sha256": files,
            "plan_fp": fingerprint_of(plan),
            "frames": frames,
        },
    )


@click.command()
@click.argument("source", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--verify", is_flag=True, help="在临时目录重建并核对，原始目录不变。")
def main(source: Path, verify: bool) -> None:
    """从 SOURCE 下的 train/images 和 train/labels 生成冻结的候选裁剪。"""
    dest = raw_source_dir(DATASET)
    try:
        if verify:
            _require(dest.is_dir(), "尚未导入标志数据")
        else:
            _require(not dest.exists() and not dest.is_symlink(), "原始目录已存在，拒绝覆盖")
        plan = read_yaml(area_dir("configs") / "sources" / f"{DATASET}.yaml")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            root = Path(temp) / DATASET
            build(source, plan, root)
            if verify:
                _require(
                    fingerprint_folder(root) == fingerprint_folder(dest), "已导入数据与复核清单不符"
                )
            else:
                root.rename(dest)
        click.echo(
            f"已核对 {len(plan['crops'])} 个裁剪，{sum(c['count'] for c in plan['crops'])} 个标志"
        )
    except (OSError, ValueError, KeyError, TypeError, PitchsideError) as exc:
        raise click.ClickException(f"无法导入栏内标志：{exc}") from exc


if __name__ == "__main__":
    main()

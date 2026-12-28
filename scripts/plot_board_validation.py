"""从已核验的验证归档绘制三种子分数和失败案例。只用类别索引和二值掩膜。"""

from __future__ import annotations

import io
from collections import Counter
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from statistics import mean, stdev

import click
import compare_board_masks as pairs
from PIL import Image, ImageChops, ImageDraw, ImageFont
from verify_football_eval import _check, _same

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.eval import board_masks
from pitchside_ads.eval.football_selection import ALL_BOARD_GROUPS, SEEDS

NAMES = {
    "ratio4": "实例掩膜下采样 ×4",
    "ratio2": "实例掩膜下采样 ×2",
    "boundary": "实例边界与缺口加权",
    "union": "多尺度并集",
    "union_edge": "并集边界加权",
    "tune": "原分割头续训",
    "phase": "四相位续训",
    "large": "高分辨率原分割头",
    "detail": "高分辨率四相位",
    "fragments": "困难片段加权",
    "background": "困难背景加权",
    "joint": "片段与背景联合",
    "tilt": "旋转扩大到 ±6°",
    "native": "高分辨率独立训练",
    "native_tilt": "高分辨率扩大旋转",
    "fusion": "整图语义融合",
    "fusion_native": "高分辨率语义融合",
    "fusion_tilt": "语义融合扩大旋转",
    "light": "局部阴影与眩光",
    "fullhd": "原图分辨率与困难片段",
}

# 022、040 为左边缘局部视图。另两帧保留整幅水平视野，所有分数均按全帧计算。
CASES = {
    "022": (0, 355, 540, 535),
    "040": (0, 285, 540, 465),
    "004": None,
    "077": None,
}
NET = "board+net+occlusion"
REST = "board+occlusion"
BG = "#FAFAF7"
INK = "#112B3B"
SUB = "#456070"
GRID = "#D6DFDF"
GREEN = "#006859"
TP, FN, FP = "#4BC3A7", "#FFB951", "#ED719B"
SCALE, WIDTH = 2, 1350


def read_groups(through, mirrored):
    """只画从原始基线起连续完成的整组。镜像仅能与同一训练引用配对。"""
    manifest = read_yaml(get_workspace() / "docs/soccernet-validation.yaml")
    _check(manifest["task"] == "board", "只适用栏面")
    order = ALL_BOARD_GROUPS[: ALL_BOARD_GROUPS.index(through) + 1]
    labels = pairs.source._labels("valid")
    _check(len(labels) == 100, "验证帧数不符")
    sizes, scenes = [], []
    for path in labels:
        label = pairs.source._read(path, "P")
        _check(label.shape == (1080, 1920) and (label == 3).any(), "验证标签与约定不符")
        scenes.append(NET if (label == 2).any() else REST)
        sizes.append((int((label == 1).sum()), label.size))
    _check(Counter(scenes) == {NET: 56, REST: 44}, "校验含网帧数")
    groups, models, refs = {}, set(), set()
    identity = None
    for key in (*order, *(("hflip",) if mirrored else ())):
        ids = manifest.get("hflip") if key == "hflip" else manifest["groups"][key]
        runs = pairs._index(ids)
        _check(sorted(runs) == list(SEEDS), f"{key} 需要完整的三个训练种子")
        for seed in SEEDS:
            r = runs[seed]
            m = r.metrics
            _check(
                [p.name for p in r.masks] == [p.name for p in labels]
                and [row["image"] for row in r.rows] == [f"valid/{p.name}" for p in labels]
                and [row["target_pixels"] for row in r.rows] == [s[0] for s in sizes]
                and [row["scene"] for row in r.rows] == scenes
                and m["ref"] not in refs
                and m["params"].get("hflip", False) is (key == "hflip"),
                f"{key} 归档的帧、场景或预测模式不符",
            )
            r.verify(sizes)
            source = {k: m[k] for k in ("dataset", "dataset_fp", "raw_fp", "split_fp")}
            if identity is None:
                identity = source
            _same(identity, source, "验证数据来源")
            refs.add(m["ref"])
            if key == "hflip":
                owner = groups[mirrored][seed].metrics
                keys = ("model", "weights_sha256", "imgsz", "arch")
                _same({k: owner[k] for k in keys}, {k: m[k] for k in keys}, "镜像权重或输入")
            else:
                _check(m["model"] not in models, "不同方案重复引用同一模型")
                models.add(m["model"])
        groups[key] = runs
    return groups, labels


def summary(runs):
    data = [runs[seed].metrics for seed in SEEDS]
    scores = [100 * m["global_iou"] for m in data]
    return {
        "scores": scores,
        "mean": mean(scores),
        "sd": stdev(scores),
        "scenes": [100 * mean(m["scenes"][k]["global_iou"] for m in data) for k in (NET, REST)],
    }


def difference(truth, pred, row):
    import numpy as np

    _check(truth.shape == pred.shape, "预测尺寸不符")
    _, [counts] = board_masks._score_frame(truth, [("board", 1.0, pred)], [0.5])
    _same({k: row[k] for k in counts}, counts, "案例掩膜与逐帧记录")
    colors = [INK, FP, FN, TP]
    lut = np.array([list(bytes.fromhex(c[1:])) for c in colors], np.uint8)
    return Image.fromarray(lut[2 * truth.astype(np.uint8) + pred.astype(np.uint8)])


def examples(runs, labels):
    examples = []
    for i, path in enumerate(labels):
        key = path.stem
        if key not in CASES:
            continue
        truth = pairs.source._read(path, "P") == 1
        tiles = []
        for run in runs:
            pred = pairs.source._read(run.masks[i], "L")
            row = run.rows[i]
            tiles.append((difference(truth, pred, row), row["iou"]))
        rect = CASES[key]
        if rect is None:
            # 区间由真值和两种预测的共同垂直范围确定，尽量涵盖远处的孤立误检。
            bounds = []
            for image, _ in tiles:
                delta = ImageChops.difference(image, Image.new("RGB", image.size, INK))
                bounds.append(delta.getbbox())
            top = min(b[1] for b in bounds)
            bottom = max(b[3] for b in bounds)
            height = min(truth.shape[0], max(640, bottom - top + 32))
            y = min(truth.shape[0] - height, max(0, (top + bottom - height) // 2))
            rect = (0, y, truth.shape[1], y + height)
        examples.append((key, [(im.crop(rect), score) for im, score in tiles]))
    _check(len(examples) == len(CASES), "缺少指定验证案例")
    return sorted(examples, key=lambda e: list(CASES).index(e[0]))


def paint(stats, labels, tiles, fonts, reference, candidate, seed):
    """在同一条全局 IoU 数轴上表示独立种子。图示分数按整帧计算。"""
    end = 324 + 49 * len(stats)
    start = end + 222
    sheet = Image.new("RGB", (SCALE * WIDTH, SCALE * (start + 4 * 214 + 122)), BG)
    draw = ImageDraw.Draw(sheet)

    @lru_cache
    def font(size, bold):
        return ImageFont.truetype(str(fonts[int(bold)]), size * SCALE)

    def text(x, y, value, size=20, color=INK, bold=False, anchor="lm"):
        draw.text(
            (x * SCALE, y * SCALE), str(value), font=font(size, bold), fill=color, anchor=anchor
        )

    def rule(x, y, right, bottom, color=GRID, width=1):
        draw.line(
            (x * SCALE, y * SCALE, right * SCALE, bottom * SCALE), fill=color, width=SCALE * width
        )

    def mark(x, y, i):
        x, y = x * SCALE, y * SCALE
        a = 5 * SCALE
        if i == 0:
            draw.ellipse((x - a, y - a, x + a, y + a), fill="#1268AD")
        elif i == 1:
            a = 6 * SCALE
            draw.polygon([(x - a, y), (x, y - a), (x + a, y), (x, y + a)], fill="#B44921")
        else:
            draw.rectangle((x - a, y - a, x + a, y + a), fill="#7056AA")

    left, right = 55, WIDTH - 55
    text(left, 48, "FOOTBALL   /   VISIBLE BOARDS        ·        验证集研究记录", 18, GREEN, True)
    text(
        right, 48, f"{len(stats)} 组    /    100 张原图    /    3 个随机种子", 18, SUB, False, "rm"
    )
    rule(left, 80, right, 80, INK, 2)
    text(left, 132, "可见广告栏分割", 44, INK, True)
    first = stats[reference]["mean"]
    last = stats[candidate]["mean"]
    text(right, 127, f"{first:.2f}%   →   {last:.2f}%", 45, GREEN, True, "rm")
    text(left, 186, "固定原图验证集上的全局 IoU，按三次训练的算术平均比较", 22, SUB)
    text(
        right,
        181,
        f"较基线提高 {last - first:.2f} 个百分点"
        if last >= first
        else f"较基线降低 {first - last:.2f} 个百分点",
        20,
        GREEN,
        True,
        "rm",
    )

    x0, x1 = 324, 855
    scores = [v for m in stats.values() for v in m["scores"]]
    lo, hi = max(0, floor((min(scores) - 0.8) / 2) * 2), min(100, ceil((max(scores) + 0.8) / 2) * 2)

    def coord(score):
        return x0 + (score - lo) * (x1 - x0) / (hi - lo)

    text(left, 247, "训练与推理方案", 19, INK, True)
    for i, s in enumerate(SEEDS):
        x = 400 + i * 139
        mark(x, 247, i)
        text(x + 15, 247, f"种子 {s}", 17, SUB)
    for x, h in ((1065, "均值 ± 标准差"), (1183, "含网 56 帧"), (right, "其余 44 帧")):
        text(x, 247, h, 17, INK, True, "rm")
    rule(left, 271, right, 271, INK)
    for n, k in enumerate(stats):
        y = 324 + 49 * n
        if k in (reference, candidate):
            draw.rectangle(
                (left * SCALE, y * SCALE, right * SCALE, (y + 49) * SCALE),
                fill=("#DAF0E8" if k == candidate else "#E6EEF3"),
            )
        rule(left, y, right, y)
    step = 2 if hi - lo <= 16 else 4 if hi - lo <= 32 else 10
    for v in range(lo, hi + 1, step):
        x = coord(v)
        text(x, 299, f"{v}%", 16, SUB, False, "mm")
        rule(x, 324, x, end)
    rule(x1, 324, x1, end)
    for n, (key, vals) in enumerate(stats.items()):
        y = 324 + 49 * n + 24
        color = GREEN if key == candidate else INK
        bold = key in (reference, candidate)
        label_size = 20
        while (
            label_size > 12
            and draw.textlength(labels[key], font=font(label_size, bold)) > (x0 - left - 27) * SCALE
        ):
            label_size -= 1
        text(left + 13, y, labels[key], label_size, color, bold)
        coords = [coord(score) for score in vals["scores"]]
        rule(min(coords), y, max(coords), y, "#91A4AC", 3)
        for i, x in enumerate(coords):
            mark(x, y + 11 * (i - 1), i)
        text(1065, y, f"{vals['mean']:.2f} ± {vals['sd']:.2f}", 20, color, bold, "rm")
        for x, value in zip((1183, right - 8), vals["scenes"], strict=True):
            text(x, y, f"{value:.2f}", 20, color, bold, "rm")
    rule(left, end, right, end, INK)
    text(
        left,
        end + 36,
        "各列单位为 %。蓝底为基线，绿底为对照。标准差按三个种子计算。含网按整帧是否有球网标签划分。",
        18,
        SUB,
    )
    text(left, end + 103, "同帧误差对照", 31, INK, True)
    text(left + 245, end + 104, f"种子 {seed}    /    图中数值为整帧 IoU", 19, SUB)
    for i, (h, c) in enumerate(zip(("命中", "漏检", "误检"), (TP, FN, FP), strict=True)):
        x = 958 + 112 * i
        draw.rectangle(
            (x * SCALE, (end + 94) * SCALE, (x + 20) * SCALE, (end + 114) * SCALE), fill=c
        )
        text(x + 30, end + 103, h, 18, INK, True)
    rule(left, end + 141, right, end + 141, INK)
    col = (201, 762)
    w = 530
    for x, name in zip(col, (reference, candidate), strict=True):
        text(x, end + 176, labels[name], 20, GREEN if name == candidate else INK, True)
    for j, (case, views) in enumerate(tiles):
        y = start + 214 * j
        text(left, y + 65, case, 30, INK, True)
        text(left, y + 103, "左侧局部" if CASES[case] else "全宽裁切", 17, SUB)
        for x, (im, score) in zip(col, views, strict=True):
            height = 172
            scale = min(w / im.width, height / im.height) * SCALE
            resized = im.resize(
                (round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS
            )
            sheet.paste(INK, (x * SCALE, y * SCALE, (x + w) * SCALE, (y + height) * SCALE))
            sheet.paste(
                resized,
                (
                    (x + w // 2) * SCALE - resized.width // 2,
                    (y + height // 2) * SCALE - resized.height // 2,
                ),
            )
            # 数值置于图像外。局部裁切不改变评分区域。
            text(x + w, y - 21, f"{score * 100:.2f}%", 17, INK, True, "rm")
    bottom = start + 4 * 214
    rule(left, bottom + 3, right, bottom + 3)
    text(
        left,
        bottom + 36,
        "各方案均在验证集的 19 个候选阈值中独立校准。图示只使用掩膜，省略原始转播画面。",
        18,
        SUB,
    )
    text(
        left,
        bottom + 71,
        "案例为指定样本，不能代表总体。所有验证帧都有可见栏面，无法据此估计无栏画面误报率。",
        18,
        SUB,
    )
    return sheet


@click.command()
@click.option(
    "--through",
    type=click.Choice(ALL_BOARD_GROUPS),
    required=True,
    help="绘制到指定的完整对照组，包含此前所有组。",
)
@click.option(
    "--reference", type=click.Choice(ALL_BOARD_GROUPS), default="ratio4", show_default=True
)
@click.option(
    "--candidate", type=click.Choice(ALL_BOARD_GROUPS), required=True, help="突出显示的组。"
)
@click.option("--hflip", is_flag=True, help="追加镜像表并以其替代示例中的候选推理，要求同组权重。")
@click.option("--seed", type=click.IntRange(min=0), required=True, help="四帧掩膜示例使用的种子。")
@click.option("--font", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--bold", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(through, reference, candidate, hflip, seed, font, bold, output):
    """生成固定发布版的验证比较图，拒绝测试归档和不完整的三种子组。"""
    try:
        _check(seed in SEEDS and output.suffix.lower() == ".png", "核对种子与输出 PNG 扩展名")
        shown = ALL_BOARD_GROUPS[: ALL_BOARD_GROUPS.index(through) + 1]
        _check(
            reference in shown and candidate in shown and (hflip or candidate != reference),
            "比较组必须在图中且不能相同",
        )
        groups, labels = read_groups(through, candidate if hflip else None)
        names = {**NAMES, "hflip": NAMES[candidate] + " + 镜像"}
        if hflip:
            candidate = "hflip"
        scores = {k: summary(runs) for k, runs in groups.items()}
        tiles = examples([groups[k][seed] for k in (reference, candidate)], labels)
        result = paint(scores, names, tiles, (font, bold), reference, candidate, seed)
        stream = io.BytesIO()
        result.save(stream, format="PNG", dpi=(220, 220))
        with output.open("xb") as f:
            f.write(stream.getbuffer())
    except (
        PitchsideError,
        OSError,
        KeyError,
        ValueError,
        IndexError,
        TypeError,
        ImportError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"{len(groups)} 组，原图全局 IoU 均值 {scores[reference]['mean']:.5f}% → {scores[candidate]['mean']:.5f}%。已写入 {output}"
    )


if __name__ == "__main__":
    main()

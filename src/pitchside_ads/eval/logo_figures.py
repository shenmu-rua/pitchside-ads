"""生成适于论文排版的静态矢量图和配套源表。仅使用标准库绘图。"""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path
from xml.sax.saxutils import escape

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_text, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.eval.logo_validation import MEASURES

INK = "#162f40"
TEXT = "#405e70"
LINE = "#ccd9dc"
TEAL = "#006b65"
BLUE = "#345ca1"
RED = "#a94224"
GREY = "#72828b"

LABELS = {
    "competition": "正确候选被占用",
    "below_threshold": "低于分数阈值",
    "poor_localization": "定位偏差",
    "no_nearby_active": "无邻近有效框",
    "duplicate": "重复检出",
    "background": "背景",
    "aspect_lt2": "长宽比不足 2",
    "lt5": "倾角 < 5°",
    "5_to_lt15": "倾角 5° 至 < 15°",
    "ge15": "倾角 ≥ 15°",
    "le128": "长边 ≤ 128 px",
    "gt128_to_256": "长边 (128, 256] px",
    "gt256_to_512": "长边 (256, 512] px",
    "gt512": "长边 > 512 px",
    "lt32": "短边 < 32 px",
    "32_to_lt64": "短边 [32, 64) px",
    "ge64": "短边 ≥ 64 px",
}


def _label(x):
    return f"比赛 {x['level']}" if x["dimension"] == "game" else LABELS[x["level"]]


def _num(v, fmt=".2f"):
    return "—" if v is None else format(v, fmt)


def _pct(v, fmt=".1f"):
    return "—" if v is None else format(v * 100, fmt) + "%"


def _delta(stats):
    v = stats["delta"]["mean"]
    return "—" if v is None else f"{100 * v:+.2f}"


class _Plot:
    def __init__(self, w, h, title, note):
        self.width = w
        self.height = h
        self.data = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
            f"<title>{escape(title)}</title><desc>{escape(note)}</desc>",
            '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
        ]
        self.text(34, 42, title, 28, weight=700)
        self.text(35, 73, note, 17, color=TEXT)
        self.line(34, 94, w - 34, 94)

    def text(self, x, y, value, size=18, anchor="start", color=INK, weight=400):
        self.data.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash=""):
        tail = f' stroke-dasharray="{dash}"' if dash else ""
        self.data.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{width}"{tail}/>'
        )

    def rect(self, x, y, w, h, color):
        self.data.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def finish(self):
        return "\n".join([*self.data, "</g></svg>", ""])


def _panels(report, title, note, height):
    n = len(report["groups"])
    columns = min(2, n)
    plot = _Plot(580 * columns, 107 + height * ((n + columns - 1) // columns), title, note)
    for i, (name, group) in enumerate(report["groups"].items()):
        x = 580 * (i % columns)
        y = 107 + height * (i // columns)
        plot.text(x + 35, y + 28, name, 22, weight=700)
        if i % columns:
            plot.line(x, y + 4, x, y + height - 22)
        if i >= columns:
            plot.line(x + 35, y - 5, x + 545, y - 5)
        yield plot, name, group, x, y


def _trace(plot, box, values, color, width, dash=""):
    left, top, w, h = box
    data = []
    for i, p in enumerate(values):
        point = f"{left + w * i / 100:.2f}"
        value = f"{top + h * (1 - p):.2f}"
        data.append(f"M {point} {value}" if not i else f"V {value} H {point}")
    suffix = f' stroke-dasharray="{dash}"' if dash else ""
    plot.data.append(
        f'<path d="{" ".join(data)}" stroke="{color}" stroke-width="{width}" '
        f'fill="none" stroke-linejoin="round"{suffix}/>'
    )


def _pr(report):
    base = report["baseline"]
    reference = report["groups"][base]
    many = len(report["groups"]) > 1
    desc = (
        "验证集 · 粗实线为三种子均值，基线面板细线为各训练种子，虚线为基线均值"
        if many
        else "验证集 · 实线为均值，细线为各训练种子"
    )
    for plot, name, group, x, y in _panels(report, "标志定位的精确率与召回率", desc, 435):
        left, top, w, h = x + 94, y + 96, 436, 266
        score = group["stats"]["AP50"]
        plot.text(
            x + 35,
            y + 57,
            f"AP50   {100 * score['mean']:.2f} ± {100 * score['sd']:.2f} %",
            18,
            color=TEXT,
        )
        plot.text(left - 2, top - 11, "精确率", 16, color=TEXT)
        for i in range(6):
            u, v = left + i * w / 5, top + h - i * h / 5
            plot.line(u, top, u, top + h)
            plot.line(left, v, left + w, v)
            plot.text(u, top + h + 24, f"{20 * i}%", 16, "middle", TEXT)
            plot.text(left - 11, v + 6, f"{20 * i}%", 16, "end", TEXT)

        box = left, top, w, h

        if name == base:
            for run in group["runs"]:
                _trace(plot, box, run["curve"], "#9ebac9", 1.5)
        else:
            _trace(plot, box, [p["mean"] for p in reference["curve"]], GREY, 2.5, "7 5")
        _trace(plot, box, [p["mean"] for p in group["curve"]], BLUE if name == base else TEAL, 3.5)
        plot.text(left + w / 2, top + h + 49, "召回率", 17, "middle", TEXT)
    return plot.finish()


def _matrix(report):
    for plot, _, group, x, y in _panels(
        report, "单类标志检测匹配矩阵", "验证集 · IoU ≥ 0.50 · 三种子平均计数", 355
    ):
        stats = group["stats"]
        x0, y0 = x + 147, y + 82
        plot.text(x0 + 94, y0 - 14, "检出标志", 17, "middle", TEXT)
        plot.text(x0 + 284, y0 - 14, "未检出", 17, "middle", TEXT)
        plot.text(x0 - 14, y0 + 51, "真值标志", 17, "end", TEXT)
        plot.text(x0 - 14, y0 + 146, "无匹配真值", 17, "end", TEXT)
        for i, (measure, label, color, bg) in enumerate(
            (
                ("tp", "正确检出", TEAL, "#def2eb"),
                ("fn", "漏检", RED, "#fff1e8"),
                ("fp", "误报", RED, "#fff1e8"),
                (None, "无固定分母", GREY, "#f0f3f5"),
            )
        ):
            u = x0 + i % 2 * 190
            v = y0 + i // 2 * 95
            plot.rect(u, v, 187, 92, bg)
            plot.text(
                u + 94,
                v + 39,
                _num(stats[measure]["mean"]) if measure else "—",
                28,
                "middle",
                color,
                700,
            )
            plot.text(u + 94, v + 70, label, 17, "middle", color)
        plot.text(
            x + 35,
            y + 305,
            f"每次评估 {group['runs'][0]['instances']} 个真值，使用各自的验证阈值。",
            17,
            color=TEXT,
        )
        plot.text(x + 35, y + 331, "检测任务没有固定的背景真负样本总数。", 17, color=TEXT)
    return plot.finish()


def _comparison(report):
    groups = report["groups"]
    p = _Plot(
        1360,
        196 + len(groups) * 69,
        "标志定位的三种子验证对照",
        "基线放在首行。数值为均值 ± 样本标准差。配对差为同种子结果相减后求平均，单位为百分点。",
    )
    for x, title in (
        (34, "训练组"),
        (482, "AP50–95 (%)"),
        (706, "对基线差"),
        (844, "AP50 (%)"),
        (1035, "F1 (%)"),
        (1220, "共同漏检数"),
    ):
        p.text(x, 127, title, 17, color=TEXT, weight=700)
    for i, (name, group) in enumerate(groups.items()):
        y = 166 + i * 69
        p.line(34, y - 24, 1326, y - 24)
        p.text(34, y + 8, name, 17, weight=700)
        for key, x in (("AP50-95", 482), ("AP50", 844), ("F1", 1035)):
            v = group["stats"][key]
            p.text(x, y + 8, f"{100 * v['mean']:.2f} ± {100 * v['sd']:.2f}", 18)
        stat = group["stats"]["AP50-95"]
        p.text(
            706,
            y + 8,
            _delta(stat),
            18,
            color=TEAL if stat["delta"]["mean"] >= 0 else RED,
            weight=700,
        )
        p.text(1306, y + 8, group["missed_by_all_seeds"], 18, "end")
    p.text(
        34,
        p.height - 24,
        "共同漏检数为三个种子在各自验证阈值下都漏检的同一批目标数。",
        17,
        color=TEXT,
    )
    return p.finish()


def _scenes(report):
    groups = report["groups"]
    h = sum(100 + 34 * len(group["scenes"]) for group in groups.values())
    p = _Plot(
        1060,
        152 + h,
        "分场次与目标形态的召回率",
        "验证集 · 三种子均值 · IoU ≥ 0.50 · 对基线差以百分点计。尺寸按模型输入缩放，真值数按目标计一次。",
    )
    y = 116
    for name, group in groups.items():
        p.text(34, y + 17, name, 20, weight=700)
        for x, title in (
            (34, "分组"),
            (312, "真值数"),
            (373, "召回率"),
            (819, "对基线差"),
            (923, "漏检"),
            (1025, "误报"),
        ):
            p.text(x, y + 48, title, 16, "start" if x in (34, 373) else "end", TEXT)
        y += 73
        last = None
        for row in group["scenes"]:
            if row["dimension"] != last:
                p.line(34, y - 15, 1025, y - 15)
                last = row["dimension"]
            st = row["stats"]
            p.text(34, y + 7, _label(row), 17)
            p.text(312, y + 7, row["gt"], 17, "end")
            value = st["recall50"]["mean"]
            if value is not None:
                p.rect(373, y - 6, 252, 12, "#e5ebef")
                p.rect(373, y - 6, 252 * value, 12, TEAL)
            p.text(709, y + 7, _pct(value), 17, "end", INK, 700)
            p.text(819, y + 7, _delta(st["recall50"]), 17, "end", TEXT)
            p.text(923, y + 7, _num(st["fn50"]["mean"]), 17, "end")
            p.text(1025, y + 7, _num(st["fp50"]["mean"]) if "fp50" in st else "—", 17, "end")
            y += 34
        y += 27
    p.text(
        34,
        p.height - 22,
        "同一目标可进入多个维度。无真值时不算召回，未配对的误报不归给真值分组。",
        16,
        color=TEXT,
    )
    return p.finish()


def _errors(report):
    groups = report["groups"]
    labels = [
        (kind, key) for kind in ("misses", "fp_types") for key in next(iter(groups.values()))[kind]
    ]
    p = _Plot(
        1080,
        167 + len(groups) * 317,
        "漏检与误报的归因",
        "三种子平均计数 · 漏检按真值计，误报按未匹配预测计。两类原因分别统计，同一处定位偏差可以同时出现。",
    )
    maximum = max(1, max(g[t][k]["mean"] for g in groups.values() for t, k in labels))
    for i, (name, group) in enumerate(groups.items()):
        y = 130 + 317 * i
        p.text(34, y, name, 20, weight=700)
        p.text(1038, y, "计数 ± 样本标准差", 16, "end", TEXT)
        for j, (kind, key) in enumerate(labels):
            v = group[kind][key]
            color = BLUE if kind == "misses" else RED
            u = y + 37 + j * 36
            if j == 4:
                p.line(34, u - 18, 1045, u - 18)
            p.text(34, u + 6, "漏检" if kind == "misses" else "误报", 17, color=color)
            p.text(114, u + 6, LABELS[key], 17)
            p.rect(320, u - 7, 530, 14, "#edf1f4")
            p.rect(320, u - 7, 530 * v["mean"] / maximum, 14, color)
            p.text(1038, u + 6, f"{v['mean']:.2f} ± {v['sd']:.2f}", 17, "end", INK)
    p.text(
        34,
        p.height - 22,
        "统计依据为归档候选与真值的几何关系，不推断模型内部原因。",
        16,
        color=TEXT,
    )
    return p.finish()


def _tables(report):
    summary = []
    runs = []
    pr = []
    scenes = []
    errors = []
    for name, group in report["groups"].items():
        for key in MEASURES:
            m = group["stats"][key]
            summary.append(
                dict(
                    group=name,
                    metric=key,
                    mean=m["mean"],
                    sample_sd=m["sd"],
                    delta=m["delta"]["mean"],
                    delta_sd=m["delta"]["sd"],
                    **{f"delta_{s}": v for s, v in zip(report["seeds"], m["paired"], strict=True)},
                )
            )
        for i, run in enumerate(group["runs"]):
            runs.append(
                dict(
                    group=name,
                    **{
                        k: run[k]
                        for k in ("seed", "ref", "model", "images", "instances", *MEASURES)
                    },
                    recovered=group["paired_objects"]["recovered"][i],
                    lost=group["paired_objects"]["lost"][i],
                )
            )
        for i, r in enumerate(report["recall_points"]):
            pr.append(
                dict(
                    group=name,
                    recall=r,
                    mean=group["curve"][i]["mean"],
                    sample_sd=group["curve"][i]["sd"],
                    **{f"precision_{run['seed']}": run["curve"][i] for run in group["runs"]},
                )
            )
        first = group["runs"][0]
        for section in ("misses", "fp_types"):
            for key, value in group[section].items():
                errors.append(
                    dict(
                        group=name,
                        dimension="all",
                        level="all",
                        images=first["images"],
                        gt=first["instances"],
                        kind=section,
                        reason=key,
                        mean=value["mean"],
                        sample_sd=value["sd"],
                    )
                )
        for scene in group["scenes"]:
            common = dict(
                group=name,
                dimension=scene["dimension"],
                level=scene["level"],
                images=scene["images"],
                gt=scene["gt"],
            )
            for k, s in scene["stats"].items():
                scenes.append(
                    dict(
                        **common,
                        metric=k,
                        mean=s["mean"],
                        sample_sd=s["sd"],
                        delta=s["delta"]["mean"],
                        delta_sd=s["delta"]["sd"],
                    )
                )
            for section in ("misses", "fp_types"):
                for k, v in scene.get(section, {}).items():
                    errors.append(
                        dict(**common, kind=section, reason=k, mean=v["mean"], sample_sd=v["sd"])
                    )
    return {"summary": summary, "seeds": runs, "pr50": pr, "scenes": scenes, "errors": errors}


def write_report(report: dict, folder: Path) -> str:
    """只写入调用方准备的空暂存目录。返回清单文件的独立摘要。"""
    if (
        report.get("scope") != "validation_only"
        or report.get("uses_holdout") is not False
        or any(folder.iterdir())
    ):
        raise ConfigError("仅可向新目录写入验证数据")
    write_json(folder / "report.json", report)
    for name, rows in _tables(report).items():
        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic_write_text(folder / f"{name}.csv", "\ufeff" + output.getvalue())
    for name, draw in (
        ("pr50", _pr),
        ("confusion", _matrix),
        ("comparison", _comparison),
        ("scenes", _scenes),
        ("errors", _errors),
    ):
        atomic_write_text(folder / f"{name}.svg", draw(report))
    manifest = folder / "manifest.json"
    write_json(
        manifest,
        {
            "schema": "football-logo-paper-v1",
            "part": "val",
            "sha256": {p.name: hash_file(p) for p in sorted(folder.iterdir())},
        },
    )
    return hash_file(manifest)

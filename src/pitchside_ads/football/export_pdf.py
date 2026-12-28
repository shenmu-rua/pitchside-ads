"""使用 Pillow 与本机字体排版 A4 图文摘要。无需下载字体或启动浏览器。"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from pitchside_ads.common.fileio import atomic_write_bytes
from pitchside_ads.football.export_tables import sample_frames, status_text, value_text
from pitchside_ads.football.export_verify import metrics, trace_lines

_INK = "#142E39"
_GREEN = "#006854"
_RULE = "#CCDAD8"
_MUTED = "#496168"
_LIGHT = "#EFF5F2"
_WIDTH, _HEIGHT = 1488, 2105
_LEFT, _RIGHT = 100, 1388


def _fonts() -> tuple[Path, Path, int]:
    options = []
    if os.name == "nt" and os.getenv("WINDIR"):
        directory = Path(os.environ["WINDIR"]) / "Fonts"
        options += [
            (directory / "msyh.ttc", directory / "msyhbd.ttc", 0),
            (directory / "Deng.ttf", directory / "Dengb.ttf", 0),
        ]
    cjk = Path("/usr/share/fonts/opentype/noto")
    options.append((cjk / "NotoSansCJK-Regular.ttc", cjk / "NotoSansCJK-Bold.ttc", 2))
    for regular, bold, index in options:
        if regular.is_file():
            return regular, bold if bold.is_file() else regular, index
    raise OSError


class _Page:
    def __init__(self, facts: dict, number: int, faces: tuple[Path, Path, int]):
        self.im = Image.new("RGB", (_WIDTH, _HEIGHT), "white")
        self.pen = ImageDraw.Draw(self.im)
        self.faces = faces
        self.cache = {}
        self.pen.rectangle((0, 0, _WIDTH, 16), fill=_GREEN)
        self.pen.rectangle((_LEFT, 74, _LEFT + 9, 106), fill=_GREEN)
        self.text(132, 74, "足球场边广告核验", 29, bold=True, ink=_GREEN)
        self.text(
            _RIGHT,
            76,
            "报告修订 " + str(facts["job"]["revision"]) + "   /   " + status_text(facts),
            25,
            right=True,
            ink=_MUTED,
            width=760,
        )
        self.line(144)
        self.line(1966)
        self.text(
            _LEFT, 2004, "业务签认只适用于本报告，素材使用和再分发权限须另行核实。", 25, ink=_MUTED
        )
        self.text(_RIGHT, 2002, f"0{number}   /   03", 27, bold=True, right=True, ink=_GREEN)

    def font(self, size, bold):
        key = size, bold
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(
                str(self.faces[int(bold)]), size, index=self.faces[2]
            )
        return self.cache[key]

    def text(self, x, y, value, size, *, width=None, bold=False, ink=_INK, right=False):
        text = " ".join(str(value).split()) if value is not None else "未记录"
        limit = width or (x - _LEFT if right else _RIGHT - x)
        font = self.font(size, bold)
        if font.getlength(text) > limit:
            left, end = 0, len(text)
            while left < end:
                mid = (left + end + 1) // 2
                if font.getlength(text[:mid] + "…") <= limit:
                    left = mid
                else:
                    end = mid - 1
            text = text[:left] + "…"
        self.pen.text((x, y), text, font=font, anchor="rt" if right else "lt", fill=ink)

    def line(self, y):
        self.pen.line((_LEFT, y, _RIGHT, y), fill=_RULE, width=2)

    def photo(self, path, x, y, w, h):
        self.pen.rectangle((x, y, x + w, y + h), fill=_LIGHT)
        with Image.open(path) as source:
            picture = ImageOps.contain(source, (w, h), Image.Resampling.LANCZOS)
            self.im.paste(picture, (x + (w - picture.width) // 2, y + (h - picture.height) // 2))
            picture.close()


def _timeline(p: _Page, facts: dict):
    rows, report = facts["frames"], facts["report"]
    if not rows:
        return
    start, end = rows[0]["start_ms"], rows[-1]["end_ms"]
    p.text(_LEFT, 1192, "时间轴", 31, bold=True)
    p.text(
        _RIGHT,
        1194,
        f"区间范围   {start / 1000:.3f} 至 {end / 1000:.3f} 秒",
        25,
        right=True,
        ink=_MUTED,
    )
    x0, x1 = 297, _RIGHT
    tracks = (
        ("广告栏可见", (f for f in rows if f["board_pixels"] > 0), "#356481"),
        ("已确认品牌", (i for b in report["brands"] for i in b["intervals"]), _GREEN),
        ("未知品牌", report["unknown"], "#AD662E"),
    )
    if facts["assessment"]["known_ms"] is None:
        tracks = (("已观察", rows, _GREEN), tracks[0])
    elif facts["assessment"]["unknown_ms"] is None:
        tracks = tracks[:2]
    for index, (label, spans, color) in enumerate(tracks):
        top = 1257 + index * 57
        p.text(_LEFT, top, label, 25, ink=_MUTED)
        p.pen.rectangle((x0, top + 3, x1, top + 22), fill=_LIGHT)
        for span in spans:
            a = x0 + round((x1 - x0) * (span["start_ms"] - start) / (end - start))
            b = x0 + round((x1 - x0) * (span["end_ms"] - start) / (end - start))
            p.pen.rectangle((a, top + 3, max(a, b - 1), top + 22), fill=color)


def _review(p: _Page, facts: dict, y: int):
    record = facts.get("acceptance")
    p.line(y)
    p.text(_LEFT, y + 45, "报告签认与复核", 33, bold=True)
    p.text(_RIGHT, y + 52, status_text(facts), 25, right=True, ink=_GREEN)
    if record:
        p.text(_LEFT, y + 118, "签认快照", 25, bold=True, ink=_GREEN)
        p.text(255, y + 118, record["sha256"], 24)
        for i, item in enumerate(record["decisions"]):
            side = "甲方" if item["role"] == "A" else "乙方"
            action = "确认" if item["decision"] == "confirm" else "退回"
            p.text(_LEFT, y + 179 + i * 55, side, 25, bold=True, ink=_GREEN)
            p.text(
                255, y + 179 + i * 55, f"{action}    /    {item['actor']}    /    {item['at']}", 25
            )
    else:
        p.text(
            _LEFT,
            y + 123,
            "未提供双方当前签认记录。完整复核轨迹见 csv/reviews.csv 和 csv/audit.csv。",
            26,
            ink=_MUTED,
        )


def _board_only(p: _Page, facts: dict):
    rows = facts["frames"]
    p.text(_LEFT, 828, "检测范围", 41, bold=True)
    p.pen.rectangle((_LEFT, 914, _RIGHT, 1097), fill=_LIGHT)
    p.text(128, 951, facts["assessment"]["note"], 29, ink=_GREEN, bold=True)
    visible = sum(r["board_pixels"] > 0 for r in rows)
    p.text(
        128,
        1027,
        f"本次采样 {len(rows)} 帧，其中 {visible} 帧检出广告栏。完整记录见 csv/frames.csv。",
        27,
    )
    _timeline(p, facts)
    p.text(_LEFT, 1478, "统计口径", 35, bold=True)
    p.text(_LEFT, 1549, "观察时长分段累计，断档和无法确认的尾帧不补时。", 28)
    p.text(_LEFT, 1604, "广告栏可见时长按检出栏面的采样区间统计，包含无法识别品牌的画面。", 28)
    p.text(_LEFT, 1659, "品牌时长、数量与估值均未评估，不能解读为零。", 28)


def _summary(p: _Page, folder: Path, facts: dict):
    image = not facts["time_applicable"]
    report, job, summary = facts["report"], facts["job"], facts["summary"]
    p.text(
        _LEFT,
        195,
        "单图空间核验"
        if image
        else "栏面可见性核验"
        if facts["assessment"]["brand_count"] is None
        else "转播曝光核验",
        68,
        bold=True,
    )
    p.text(
        _LEFT,
        301,
        f"{job.get('match_name') or '未记录比赛'}   /   {job.get('title') or '未记录标题'}",
        35,
        bold=True,
    )
    p.text(_LEFT, 371, f"任务  {job['id']}      播出版本  {job['video_id']}", 26, ink=_MUTED)
    p.pen.rounded_rectangle((_LEFT, 448, _RIGHT, 777), radius=18, fill=_INK)
    labels = dict(metrics(facts))
    assessment = facts["assessment"]
    assessed = assessment["brand_count"] is not None
    label = "栏面占比" if image else "确认品牌覆盖时长" if assessed else "广告栏可见时长"
    p.text(148, 505, label, 31, bold=True, ink="#AEDECD")
    p.text(145, 582, labels.pop(label), 70, bold=True, ink="white", width=610)
    p.pen.line((784, 493, 784, 730), fill="#47636D", width=2)
    for i, (name, value) in enumerate(labels.items()):
        top = (506 + i * 65) if not image else (514 + i * 83)
        p.text(830, top, name, 27, width=273, ink="#C2DCD6")
        p.text(1340, top, value, 29, width=234, right=True, bold=True, ink="white")
    if image:
        p.text(_LEFT, 830, "单图没有时间轴，不计时、不计价。", 33, bold=True)
        row = facts["frames"][0]
        name = row["overlay"] or row["original"] or row["mask"]
        if name:
            p.photo(folder / name, _LEFT, 910, 1288, 715)
            p.text(_LEFT, 1661, "图 1   /   当前画面留存的取证图片", 26, ink=_MUTED)
        else:
            p.text(_LEFT, 975, "当前仅有帧记录，未留存图片。", 31, ink=_MUTED)
    elif not assessed:
        _board_only(p, facts)
    else:
        p.text(_LEFT, 828, "品牌曝光与估值", 41, bold=True)
        p.text(
            _RIGHT,
            844,
            f"确认品牌 {len(report['brands'])} 个     /     明细见 csv/brands.csv",
            25,
            right=True,
            ink=_MUTED,
        )
        p.pen.rectangle((_LEFT, 914, _RIGHT, 981), fill=_LIGHT)
        cells = [(123, 284), (443, 139), (611, 192), (837, 199), (1061, 310)]
        for (x, w), title in zip(
            cells, ("品牌", "区间数", "露出秒数", "等效秒数", "估值"), strict=True
        ):
            p.text(x, 933, title, 26, bold=True, width=w, ink=_GREEN)
        for i, b in enumerate(report["brands"][:5]):
            y = 1010 + i * 81
            values = (
                b["brand_id"],
                b["count"],
                f"{b['duration_ms'] / 1000:.3f}",
                f"{b['equivalent_ms'] / 1000:.3f}",
                value_text(b),
            )
            for (x, w), value in zip(cells, values, strict=True):
                p.text(x, y, value, 26, width=w)
            p.line(y + 53)
        if not report["brands"]:
            p.text(
                123,
                1028,
                "没有达到当前规则的确认品牌。该结果不能用于断言画面中没有品牌。",
                29,
                ink=_MUTED,
            )
        elif len(report["brands"]) > 5:
            p.text(123, 1411, "仅列报告顺序中的前五个品牌，完整结果见核验包。", 25, ink=_MUTED)
        if len(report["brands"]) <= 2:
            _timeline(p, facts)
        p.text(_LEFT, 1478, "统计口径", 35, bold=True)
        p.text(
            _LEFT,
            1549,
            "同品牌取时间并集，同屏取质量最高的候选。未知和已确认品牌可能同时出现。",
            28,
        )
        p.text(
            _LEFT,
            1604,
            "等效时长已按画面质量加权。情景估值采用假设费率，未列金额不能解读为零。",
            28,
        )
        p.text(
            _LEFT,
            1659,
            assessment["note"],
            28,
        )
    p.line(1730)
    p.text(_LEFT, 1775, "适用限制", 32, bold=True, ink=_GREEN)
    p.text(
        _LEFT,
        1836,
        "  /  ".join(summary["limitations"]) or "未附专项说明，仍需核实素材来源及适用条件。",
        28,
    )
    p.text(
        _LEFT,
        1894,
        "完整限制及单图候选信息请查看报告正文与帧清单。"
        if image
        else "完整限制、时间索引、复核前后值及费率依据请查看报告正文与明细表。",
        25,
        ink=_MUTED,
    )


def _evidence(p: _Page, folder: Path, facts: dict):
    image = not facts["time_applicable"]
    p.text(_LEFT, 195, "取证图片与独立核对", 59, bold=True)
    rows = facts["frames"]
    saved = sum(bool(f["overlay"] or f["original"] or f["mask"]) for f in rows)
    p.text(
        _LEFT,
        297,
        f"共 {len(rows)} 条观察，{saved} 条留图。下列图片取自交付包，完整清单见 csv/frames.csv。",
        29,
        ink=_MUTED,
    )
    if image:
        items = [(rows[0], key) for key in ("original", "overlay", "mask") if rows[0][key]]
    else:
        items = [
            (r, "overlay" if r["overlay"] else "original" if r["original"] else "mask")
            for r in sample_frames(facts)
        ]
    for i, (row, key) in enumerate(items):
        top = 395 + i * 382
        p.photo(folder / row[key], _LEFT, top, 574, 322)
        x = 722
        label = {"original": "原始画面", "overlay": "叠加图", "mask": "可见栏面掩膜"}[key]
        p.text(x, top + 9, f"帧 {row['frame_index']}   /   {label}", 34, bold=True)
        time = (
            f"时间区间  [{row['start_ms']}, {row['end_ms']}) 毫秒" if not image else "单图空间记录"
        )
        p.text(x, top + 76, time, 27)
        p.text(
            x,
            top + 132,
            f"{row['width']} × {row['height']} 像素      栏面占比 {row['area_ratio']:.2%}",
            27,
        )
        p.text(x, top + 196, row[key], 25, ink=_GREEN)
        p.text(x, top + 252, "SHA-256  " + row[key + "_sha256"][:24] + "…", 23, ink=_MUTED)
        p.line(top + 351)
    if not items:
        p.text(_LEFT, 421, "当前未留图。原始观察和帧级数据仍可通过明细表核对。", 29, ink=_MUTED)
    y = 1560 if len(items) >= 3 else 395 + max(1, len(items)) * 382 + 40
    p.text(_LEFT, y, "证据摘要", 35, bold=True)
    for i, (label, sha) in enumerate(
        (
            ("报告", facts["report_sha256"]),
            ("帧清单", facts["summary"]["frames_sha256"]),
            ("来源", facts["summary"].get("source_sha256")),
        )
    ):
        p.text(_LEFT, y + 72 + 58 * i, label, 25, ink=_GREEN, bold=True)
        p.text(239, y + 72 + 58 * i, sha, 24, ink=_INK)
    p.text(
        _LEFT,
        y + 266,
        "从可信渠道核对清单与校验器后，可在解压目录运行 python -I -B verify.py。",
        26,
    )
    p.text(
        _LEFT, y + 320, "文件摘要可核对内容变化，不能单独证明资料来源或签认者身份。", 26, ink=_MUTED
    )
    if len(items) < 3:
        _review(p, facts, y + 397)


def _trace(p: _Page, _folder: Path, facts: dict):
    p.text(_LEFT, 195, "模型与素材来源", 59, bold=True)
    p.text(_LEFT, 294, facts["assessment"]["note"], 28, ink=_MUTED)
    top = 367
    for title, rows in trace_lines(facts):
        p.line(top)
        p.text(_LEFT, top + 26, title, 31, bold=True, ink=_GREEN)
        top += 83
        for row in rows:
            size = 26
            while size > 21 and p.font(size, False).getlength(row) > _RIGHT - _LEFT:
                size -= 1
            p.text(_LEFT, top, row, size)
            top += 44
        top += 16
    p.text(
        _LEFT,
        1893,
        "各阶段参数和完整摘要见 csv/provenance.csv。权重及原始录像不随核验包交付。",
        25,
        ink=_MUTED,
    )


def write_pdf(folder: Path, facts: dict) -> str | None:
    """缺少可用中文字体或 Pillow PDF 编码器时保留完整的其他交付件。"""
    try:
        faces = _fonts()
    except OSError:
        return "缺少可用的本机中文字体"
    pages = []
    try:
        for number, render in enumerate((_summary, _evidence, _trace), 1):
            page = _Page(facts, number, faces)
            pages.append(page.im)
            render(page, folder, facts)
        stream = BytesIO()
        pages[0].save(
            stream,
            format="PDF",
            resolution=180,
            save_all=True,
            append_images=pages[1:],
            title="足球场边广告核验报告",
            quality=94,
            subsampling=0,
        )
    except (OSError, ValueError, ImportError, KeyError):
        return "本机字体或图文 PDF 编码不可用"
    finally:
        for page in pages:
            page.close()
    atomic_write_bytes(folder / "report.pdf", stream.getvalue())
    return None

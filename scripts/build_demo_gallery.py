"""生成供本机流程验证的文字参考图。不得当成已校准或官方授权的图标集。"""

import re
from pathlib import Path

import click
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import pretrained_dir
from pitchside_ads.football.brand_gallery import local_path, read_gallery
from pitchside_ads.football.bundle import new_output
from pitchside_ads.models.dino_features import SHA256

NAMES = {
    "crypto.com": ("crypto.com", "#09224A"),
    "byjus": ("BYJU'S", "#6C228D"),
    "vivo": ("vivo", "#1458C0"),
    "qatar-airways": ("QATAR AIRWAYS", "#660F35"),
    "budweiser": ("Budweiser", "#BD0017"),
    "hisense": ("Hisense", "#00A699"),
    "hyundai": ("HYUNDAI", "#093064"),
    "coca-cola": ("Coca-Cola", "#DF0A12"),
    "adidas": ("adidas", "#101010"),
    "visa": ("VISA", "#132D91"),
    "kia": ("KIA", "#091520"),
    "mcdonalds": ("McDonald's", "#CA111A"),
    "wanda": ("WANDA", "#133E90"),
    "mengniu": ("MENGNIU", "#038647"),
    "qatar-energy": ("QatarEnergy", "#005A91"),
}


EXTRA_NAMES = {
    "mastercard": ("mastercard", "#181818"),
    "heineken": ("Heineken", "#007534"),
    "pepsi": ("PEPSI", "#004785"),
    "playstation": ("PlayStation", "#073FA6"),
    "fedex": ("FedEx", "#4C148C"),
    "turkish-airlines": ("TURKISH AIRLINES", "#BA001A"),
    "emirates": ("Emirates", "#C40A18"),
    "oppo": ("OPPO", "#006844"),
    "nike": ("NIKE", "#121212"),
    "puma": ("PUMA", "#161616"),
}

# 仅作该赛事片段的检索词表，不表示赞助关系。与其他赛事分库以免强制跨场匹配。
CUP_NAMES = {
    "u-power": ("U-Power", "#202124"),
    "taco-bell": ("TACO BELL", "#603878"),
    "amc-plus": ("amc+", "#102834"),
    "rodilla": ("RODILLA", "#164138"),
    "ebro": ("EBRO", "#161616"),
    "hsn": ("HSN", "#DB5220"),
    "norauto": ("Norauto", "#193979"),
    "alyco": ("ALYCO", "#F1BC46"),
    "visit-cantabria": ("visit cantabria", "#181818"),
    "code-red": ("Code Red", "#AE1126"),
    "dunkin": ("DUNKIN'", "#D33463"),
    "yatekomo": ("YATEKOMO", "#EFCC38"),
    "prolaboral": ("prolaboral", "#009CA6"),
    "nescafe": ("NESCAFÉ", "#A62231"),
}


def _variants(font, text, hue, expanded):
    x0, y0, x1, y1 = font.getbbox(text)
    for name, background, ink in [("dark", hue, "white"), ("light", "white", hue)]:
        tile = Image.new("RGB", (x1 - x0 + 40, y1 - y0 + 24), background)
        ImageDraw.Draw(tile).text((20 - x0, 12 - y0), text, font=font, fill=ink)
        yield name, tile
        if expanded:
            width = max(1, round(tile.width / tile.height * 16 * 0.7))
            yield f"{name}-narrow", tile.resize((width, 16), Image.Resampling.LANCZOS)


def _broadcast_variants(key, text, hue, font, italic, script):
    """转播小字样本。保留原图库，不从录像或标注中提取像素。"""
    if key not in {"hisense", "budweiser", "crypto.com"}:
        return
    face = {"hisense": italic, "budweiser": script}.get(key, font)
    x, y, right, bottom = face.getbbox(text)
    sizes = [(72, 12, 1.2, False)]
    if key == "hisense":
        sizes = [(132, 22, 1.2, False), (48, 12, 0.6, True)]
    for width, height, blur, light in sizes:
        background, ink = ("white", hue) if light else (hue, "white")
        tile = Image.new("RGB", (right - x + 8, bottom - y + 6), background)
        ImageDraw.Draw(tile).text((4 - x, 3 - y), text, font=face, fill=ink)
        small = tile.resize((width, height), Image.Resampling.LANCZOS)
        yield (
            "broadcast-light" if light else "broadcast-dark",
            small.filter(ImageFilter.GaussianBlur(blur)),
        )


def _block_letters(light):
    """用统一粗细的横竖笔画排出方体 EBRO，模拟窄屏上的矩形字形。"""
    tile = Image.new("RGB", (490, 120), "#dedbd4" if light else "#161616")
    draw = ImageDraw.Draw(tile)
    for index, letter in enumerate("EBRO"):
        x = 14 + 120 * index
        strokes = [(x, 12, x, 108), (x, 12, x + 98, 12)]
        if letter != "R":
            strokes.append((x, 108, x + 98, 108))
        if letter != "O":
            strokes.append((x, 60, x + 98, 60))
        if letter != "E":
            strokes.append((x + 98, 12, x + 98, 108))
        for stroke in strokes:
            draw.line(stroke, fill="#333333" if light else "white", width=14)
    return tile


def _cup_variants(key, text, hue, font, font_dir, italic_font, script_font):
    styles = {
        "amc-plus": ("GOTHIC.TTF", 3),
        "taco-bell": ("ARIALNBI.TTF", 5),
        "hsn": (italic_font, 3),
        "code-red": (script_font, 4),
        "nescafe": ("ARIALNBI.TTF", 4),
        "yatekomo": ("ARIALN.TTF", 4),
    }
    ink = {"alyco": "black", "yatekomo": "black", "amc-plus": "#9CDEE0"}.get(key, "white")
    x, y, right, bottom = font.getbbox(text)
    for light in (False, True):
        tile = Image.new("RGB", (right - x + 10, bottom - y + 8), ink if light else hue)
        ImageDraw.Draw(tile).text((5 - x, 4 - y), text, font=font, fill=hue if light else ink)
        name = "cup-light" if light else "cup-dark"
        yield name, tile
        small = tile.resize((round(16 * tile.width / tile.height), 16), Image.Resampling.LANCZOS)
        yield f"{name}-small", small.filter(ImageFilter.GaussianBlur(0.7))
        if key == "ebro":
            styled, aspect, heights = _block_letters(light), 4, (16, 32)
        elif key in styles and (not light or key in {"nescafe", "code-red"}):
            filename, aspect = styles[key]
            try:
                face = ImageFont.truetype(str(font_dir / filename) if font_dir else filename, 72)
            except OSError as exc:
                raise click.ClickException(
                    f"无法加载杯赛字体 {filename}，请检查 --cup-font-dir"
                ) from exc
            left, top, r, b = face.getbbox(text)
            styled = Image.new("RGB", (r - left + 8, b - top + 6), ink if light else hue)
            ImageDraw.Draw(styled).text(
                (4 - left, 3 - top), text, font=face, fill=hue if light else ink
            )
            heights = (32,)
        else:
            continue
        for height in heights:
            reduced = styled.resize((aspect * height, height), Image.Resampling.LANCZOS)
            for blur in (0.5, 1.2):
                yield (
                    f"{name}-style-{height}-{blur}",
                    reduced.filter(ImageFilter.GaussianBlur(blur)),
                )


def build(
    root: Path,
    font_name: str,
    weights: Path,
    *,
    expanded: bool = False,
    extra_brands: bool = False,
    narrow: bool = False,
    broadcast: bool = False,
    cup: bool = False,
    cup_font_dir: Path | None = None,
    italic_font: str = "arialbi.ttf",
    script_font: str = "BRUSHSCI.TTF",
    additional: dict[str, tuple[str, str]] | None = None,
) -> None:
    """仅消费本机字体和预训练文件，不读比赛或测试图像。"""
    if cup and (expanded or extra_brands or narrow or broadcast or additional):
        raise click.ClickException("杯赛独立图库不能与其他品牌或模板选项混用")
    if not weights.is_file() or hash_file(weights) != SHA256:
        raise click.ClickException("需要已核对的本机 DINOv2 权重")
    try:
        font = ImageFont.truetype(font_name, 72)
        if broadcast:
            italic = ImageFont.truetype(italic_font, 72)
            script = ImageFont.truetype(script_font, 72)
    except OSError as exc:
        raise click.ClickException("无法加载图库字体，请检查字体文件和命令行字体参数") from exc
    references = []
    brands = NAMES | EXTRA_NAMES if expanded or extra_brands else NAMES.copy()
    if cup:
        brands = CUP_NAMES.copy()
    for key, entry in (additional or {}).items():
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?", key) or key in brands:
            raise click.ClickException("附加品牌编号格式无效或已存在")
        local_path(str(root / key))
        brands[key] = entry
    for key, (text, hue) in brands.items():
        variants = list(
            _cup_variants(key, text, hue, font, cup_font_dir, italic_font, script_font)
            if cup
            else _variants(font, text, hue, expanded or narrow)
        )
        if broadcast:
            variants.extend(_broadcast_variants(key, text, hue, font, italic, script))
        for name, tile in variants:
            path = root / key / f"{name}.png"
            path.parent.mkdir(exist_ok=True)
            tile.save(path)
            references.append(
                dict(
                    brand_id=key,
                    image=path.relative_to(root).as_posix(),
                    sha256=hash_file(path),
                    source="original",
                    origin=f"typeset-v1-{key}-{name}",
                    split="reference",
                )
            )
    path = root / "gallery.json"
    write_json(path, dict(schema="football-brand-gallery-v1", references=references))
    digest, refs = read_gallery(str(path), hash_file(path), ())
    for ref in refs:
        ref.read().close()
    write_json(
        root / "config.json",
        {
            "schema": "football-model-sources-v1",
            "galleries": {
                "cup" if cup else "sponsors": {
                    "gallery": path.name,
                    "gallery_sha256": digest,
                    "weights": str(weights.absolute()),
                }
            },
        },
    )


@click.command()
@click.argument("target", type=click.Path(path_type=Path))
@click.option("--font", default="arialbd.ttf", show_default=True, help="本机 TrueType 字体")
@click.option("--expanded", is_flag=True, help="增加品牌和窄版低分辨率模板，仍只供复核")
@click.option("--extra-brands", is_flag=True, help="单独增加十个品牌")
@click.option("--narrow", is_flag=True, help="单独增加低分辨率窄版模板")
@click.option("--broadcast", is_flag=True, help="增加四张转播用低分辨率文字模板，仅供复核")
@click.option("--cup", is_flag=True, help="单独生成西班牙杯赛片段的候选图库，仅供复核")
@click.option(
    "--cup-font-dir",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    help="杯赛样式字体目录",
)
@click.option("--italic-font", default="arialbi.ttf", show_default=True, help="转播模板的斜体")
@click.option("--script-font", default="BRUSHSCI.TTF", show_default=True, help="转播模板的手写体")
def main(
    target: Path,
    font: str,
    expanded: bool,
    extra_brands: bool,
    narrow: bool,
    broadcast: bool,
    cup: bool,
    cup_font_dir: Path | None,
    italic_font: str,
    script_font: str,
):
    """在新目录 TARGET 中生成未校准的演示图库和配置片段。"""
    with new_output(target) as root:
        build(
            root,
            font,
            pretrained_dir() / "dinov2-small.bin",
            expanded=expanded,
            extra_brands=extra_brands,
            narrow=narrow,
            broadcast=broadcast,
            cup=cup,
            cup_font_dir=cup_font_dir,
            italic_font=italic_font,
            script_font=script_font,
        )
    click.echo(f"演示图库已生成，须复核候选。{target / 'config.json'}")


if __name__ == "__main__":
    main()

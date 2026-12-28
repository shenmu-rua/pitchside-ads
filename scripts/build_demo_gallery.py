"""生成供本机流程验证的文字参考图。不得当成已校准或官方授权的图标集。"""

import re
from pathlib import Path

import click
from PIL import Image, ImageDraw, ImageFont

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


def _variants(font, text, hue, expanded):
    x0, y0, x1, y1 = font.getbbox(text)
    for name, background, ink in [("dark", hue, "white"), ("light", "white", hue)]:
        tile = Image.new("RGB", (x1 - x0 + 40, y1 - y0 + 24), background)
        ImageDraw.Draw(tile).text((20 - x0, 12 - y0), text, font=font, fill=ink)
        yield name, tile
        if expanded:
            width = max(1, round(tile.width / tile.height * 16 * 0.7))
            yield f"{name}-narrow", tile.resize((width, 16), Image.Resampling.LANCZOS)


def build(
    root: Path,
    font_name: str,
    weights: Path,
    *,
    expanded: bool = False,
    extra_brands: bool = False,
    narrow: bool = False,
    additional: dict[str, tuple[str, str]] | None = None,
) -> None:
    """仅消费本机字体和预训练文件，不读比赛或测试图像。"""
    if not weights.is_file() or hash_file(weights) != SHA256:
        raise click.ClickException("需要已核对的本机 DINOv2 权重")
    font = ImageFont.truetype(font_name, 72)
    references = []
    brands = NAMES | EXTRA_NAMES if expanded or extra_brands else NAMES.copy()
    for key, entry in (additional or {}).items():
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?", key) or key in brands:
            raise click.ClickException("附加品牌编号格式无效或已存在")
        local_path(str(root / key))
        brands[key] = entry
    for key, (text, hue) in brands.items():
        for name, tile in _variants(font, text, hue, expanded or narrow):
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
                "sponsors": {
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
def main(target: Path, font: str, expanded: bool, extra_brands: bool, narrow: bool):
    """在新目录 TARGET 中生成未校准的演示图库和配置片段。"""
    with new_output(target) as root:
        build(
            root,
            font,
            pretrained_dir() / "dinov2-small.bin",
            expanded=expanded,
            extra_brands=extra_brands,
            narrow=narrow,
        )
    click.echo(f"演示图库已生成，须复核候选。{target / 'config.json'}")


if __name__ == "__main__":
    main()

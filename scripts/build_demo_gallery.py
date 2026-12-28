"""生成供本机流程验证的文字参考图。不得当成已校准或官方授权的图标集。"""

from pathlib import Path

import click
from PIL import Image, ImageDraw, ImageFont

from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import pretrained_dir
from pitchside_ads.football.brand_gallery import read_gallery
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


def build(root: Path, font_name: str, weights: Path) -> None:
    """仅消费本机字体和预训练文件，不读比赛或测试图像。"""
    if not weights.is_file() or hash_file(weights) != SHA256:
        raise click.ClickException("需要已核对的本机 DINOv2 权重")
    font = ImageFont.truetype(font_name, 72)
    references = []
    for key, (text, hue) in NAMES.items():
        for name, background, ink in [("dark", hue, "white"), ("light", "white", hue)]:
            path = root / key / f"{name}.png"
            path.parent.mkdir(exist_ok=True)
            x0, y0, x1, y1 = font.getbbox(text)
            tile = Image.new("RGB", (x1 - x0 + 40, y1 - y0 + 24), background)
            ImageDraw.Draw(tile).text((20 - x0, 12 - y0), text, font=font, fill=ink)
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
def main(target: Path, font: str):
    """在新目录 TARGET 中生成未校准的演示图库和配置片段。"""
    with new_output(target) as root:
        build(root, font, pretrained_dir() / "dinov2-small.bin")
    click.echo(f"演示图库已生成，须复核候选。{target / 'config.json'}")


if __name__ == "__main__":
    main()

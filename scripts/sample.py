"""生成隔离的几何测试图，不写入正式比赛数据集。"""

from PIL import Image, ImageDraw

from pitchside_ads.common.paths import raw_source_dir


def main():
    root = raw_source_dir("football-smoke")
    marker = root / ".synthetic"
    if root.exists() and not marker.exists() and any(root.iterdir()):
        # 允许对上一版无标记的同一套合成样本做只读复用。
        if (root / "classes.txt").is_file() and len(list(root.glob("match*/frame*.png"))) == 40:
            return
        raise FileExistsError(f"拒绝改写已有数据目录 {root}")
    root.mkdir(parents=True, exist_ok=True)
    marker.touch()
    (root / "classes.txt").write_text("board\n", encoding="utf8")
    for i in range(40):
        path = root / f"match{i:02d}"
        path.mkdir(exist_ok=True)
        im = Image.new("RGB", (320, 160), (14 + i, 110 + i, 50))
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 319, 55), fill=(36, 38, 48 + i))
        draw.text((4, 4), f"SYNTHETIC {i}", fill="white")
        label = ""
        if i % 7:
            draw.polygon([(32, 32), (288, 32), (288, 64), (32, 64)], fill=(200, 180 + i, 45))
            label = "0 0.1 0.2 0.9 0.2 0.9 0.4 0.1 0.4\n"
        im.save(path / f"frame{i}.png")
        (path / f"frame{i}.txt").write_text(label, encoding="utf8")


if __name__ == "__main__":
    main()

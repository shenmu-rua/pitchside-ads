"""数据模块测试的公共夹具：在临时目录里现场生成图片，测试不依赖任何外部数据。"""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from pitchside_ads.data.core.model import Box, Obj, Sample


@pytest.fixture
def make_image():
    """生成一张图片并返回路径。

    用法：``make_image(path, size=(64, 48), orientation=6, rect=(10, 5, 25, 15))``。size 是文件里像素
    方向的宽高；orientation 是写进 EXIF 的方向；rect 给出时画一个红色实心矩形（像素范围，含右下角之前）。
    """

    def make(
        path: Path,
        size: tuple[int, int] = (64, 48),
        orientation: int = 1,
        rect: tuple[int, int, int, int] | None = None,
    ) -> Path:
        image = Image.new("RGB", size, (235, 235, 235))
        if rect is not None:
            x1, y1, x2, y2 = rect
            ImageDraw.Draw(image).rectangle((x1, y1, x2 - 1, y2 - 1), fill=(220, 20, 20))
        path.parent.mkdir(parents=True, exist_ok=True)
        exif = Image.Exif()
        if orientation != 1:
            exif[0x0112] = orientation
        image.save(path, exif=exif.tobytes())
        return path

    return make


@pytest.fixture
def write_config(workspace):
    """在临时工作区里写一份数据集配置，返回它的路径。用法：``write_config("helmet", "name: helmet\\n...")``。"""

    def write(name: str, text: str) -> Path:
        path = workspace / "configs" / "datasets" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return write


@pytest.fixture
def demo_dataset(tmp_path, make_image):
    """一份很小的演示数据：返回（图片目录, 样本列表）。

    覆盖三种标注状态、两个类别、带小数的坐标、贴着图片边缘的框，以及一张竖拍照片（EXIF 方向 6）。
    """
    root = tmp_path / "demo_images"
    make_image(root / "site01" / "cam1_0001.jpg", size=(64, 48))
    make_image(root / "site01" / "cam1_0002.jpg", size=(64, 48))
    make_image(root / "site02" / "cam2_0001.jpg", size=(64, 48))
    make_image(root / "site02" / "portrait.jpg", size=(64, 48), orientation=6)  # 显示为 48×64
    make_image(root / "site02" / "unlabeled.jpg", size=(64, 48))
    samples = [
        Sample(
            "site01/cam1_0001.jpg",
            64,
            48,
            "labeled",
            (Obj("helmet", Box(10.25, 5, 30, 20.5)), Obj("head", Box(40, 10, 52.75, 22))),
        ),
        Sample("site01/cam1_0002.jpg", 64, 48, "no_objects"),
        Sample("site02/cam2_0001.jpg", 64, 48, "labeled", (Obj("helmet", Box(0, 0, 64, 48)),)),
        Sample("site02/portrait.jpg", 48, 64, "labeled", (Obj("head", Box(5, 10, 20, 30)),)),
        Sample("site02/unlabeled.jpg", 64, 48, "unlabeled"),
    ]
    return root, samples


@pytest.fixture
def task_objects():
    """四种任务各一个目标：任务名 → Obj。框都一样，区别在有没有轮廓、关键点。"""
    box = Box(10, 5, 30, 25)
    triangle = (10, 5, 30, 5, 20, 25)
    tilted = (20, 5, 30, 15, 20, 25, 10, 15)  # 转了 45° 的正方形
    person = ((12, 8, 2), (28, 8, 1), (0, 0, 0))  # 可见、被遮挡、没有标注
    return {
        "detect": Obj("a", box),
        "segment": Obj("a", box, polygons=(triangle,)),
        "obb": Obj("a", box, polygons=(tilted,)),
        "pose": Obj("a", box, keypoints=person),
    }


@pytest.fixture
def lay_out(make_image):
    """按一种摆法放好 train、valid 各一张图，两份里的文件名都叫 a：配串了，框或身份就不对。

    用法：``lay_out(root, "{p}/images/a.jpg", "{p}/labels/a.txt", 标注内容)``，{p} 会换成 train、valid。
    """

    def lay(root: Path, image: str, label: str, text: str) -> None:
        for part in ("train", "valid"):
            make_image(root / image.format(p=part), size=(64, 48))
            path = root / label.format(p=part)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    return lay


@pytest.fixture
def raw_voc(workspace, demo_dataset, write_config):
    """在临时工作区里放一份 VOC 格式的原始数据 data/raw/helmet/，并写好数据集配置 helmet。返回演示样本。"""
    # 只在用到时导入：不用这个夹具的测试不需要转换子包
    from pitchside_ads.data.convert.registry import WRITERS

    images, samples = demo_dataset
    WRITERS.get("voc")(
        samples, workspace / "data" / "raw" / "helmet", classes=("helmet", "head"), images=images
    )
    write_config(
        "helmet", "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
    )
    return samples


@pytest.fixture
def many_samples():
    """生成一批样本（不需要图片：划分只看样本清单）。

    用法：``many_samples(200)``。样本身份是 ``site01/cam1_0001.jpg`` 这样的形式，分布在 4 个工地、
    每个工地 2 台相机；大约一成的样本带 head，其余带 helmet，少数“无目标”。同样的参数总是生成同样的样本。
    """

    def make(n: int = 200, start: int = 0) -> list[Sample]:
        samples = []
        for i in range(start, start + n):
            site, cam = i % 4 + 1, i // 4 % 2 + 1
            sample_id = f"site{site:02d}/cam{cam}_{i:04d}.jpg"
            if i % 17 == 0:
                samples.append(Sample(sample_id, 64, 48, "no_objects"))
                continue
            cls = "head" if i % 10 == 3 else "helmet"
            samples.append(Sample(sample_id, 64, 48, "labeled", (Obj(cls, Box(1, 1, 10, 10)),)))
        return samples

    return make


@pytest.fixture
def raw_helmet(workspace, make_image, write_config):
    """在临时工作区里放一份 24 张图的 VOC 原始数据 data/raw/helmet/（3 个工地），并写好配置。返回样本。

    比 raw_voc 大一些：划分、生成版本这类测试需要足够的样本才有意义。D4 起要经过质检，所以数据是干净的：
    每张图内容不同，每张都同时有 helmet 和 head。
    """
    from pitchside_ads.data.convert.registry import WRITERS

    images = workspace / "demo_images"
    samples = []
    for i in range(24):
        sample_id = f"site{i % 3 + 1:02d}/cam1_{i:04d}.jpg"
        # 每张图内容都不同：否则是重复图
        make_image(images / sample_id, size=(32, 24), rect=(i, 0, i + 4, 4))
        # 每张都有两类：每份都覆盖
        objects = (Obj("helmet", Box(2, 2, 12, 12)), Obj("head", Box(14, 2, 24, 12)))
        samples.append(Sample(sample_id, 32, 24, "labeled", objects))
    WRITERS.get("voc")(
        samples, workspace / "data" / "raw" / "helmet", classes=("helmet", "head"), images=images
    )
    write_config(
        "helmet", "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
    )
    return sorted(samples, key=lambda s: s.id)


@pytest.fixture
def extra_checks(monkeypatch):
    """临时往检查项表里加几项演示用的检查（测试结束后自动撤掉）。

    用法：``extra_checks(Broken, name="broken", cost="light", gate="pre")``，返回登记的名字。
    """
    from pitchside_ads.data.validate.registry import CHECKS, check

    # 换成一份副本：测试里的登记不影响别的测试
    monkeypatch.setattr(CHECKS, "_entries", dict(CHECKS._entries))

    def add(cls, *, name: str, cost: str = "light", gate: str = "pre", codes=("demo",)) -> str:
        check(name, description="演示用的检查项", cost=cost, gate=gate, codes=codes)(cls)
        return name

    return add

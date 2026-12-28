"""导出训练格式：按划分分目录写出 YOLO，data.yaml 由程序生成，路径相对、类别顺序取自配置。"""

from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.data.convert.export import export_training
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.model import Split

CLASSES = ("helmet", "head")


def assign(samples, test_ids=(), val_ids=()):
    """手工给出一个划分：指定的进 test、val，其余进 train。"""
    parts = {
        s.id: "test" if s.id in test_ids else "val" if s.id in val_ids else "train" for s in samples
    }
    return Split("manual", {}, parts)


def test_export_writes_each_part(demo_dataset, tmp_path):
    """每一份一个子目录，里面是完整的 YOLO 格式，读回来正好是这一份的样本。"""
    images, samples = demo_dataset
    split = assign(samples, test_ids={"site02/portrait.jpg"}, val_ids={"site01/cam1_0002.jpg"})
    export_training(samples, split, tmp_path / "yolo", classes=CLASSES, images=images)
    for part in ("train", "val", "test"):
        back = READERS.get("yolo")(tmp_path / "yolo" / part).samples
        assert [s.id for s in back] == split.ids(part)


def test_data_yaml_is_generated_with_relative_paths(demo_dataset, tmp_path):
    """data.yaml：没有 path、没有绝对路径；类别顺序取自类别表；文件头写明不要手改。"""
    images, samples = demo_dataset
    export_training(samples, assign(samples), tmp_path / "yolo", classes=CLASSES, images=images)
    data_yaml = tmp_path / "yolo" / "data.yaml"
    assert read_yaml(data_yaml) == {
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 2,
        "names": ["helmet", "head"],
    }
    assert data_yaml.read_text(encoding="utf-8").startswith("# 由程序生成，请勿手改")


def test_empty_part_still_has_its_folders(demo_dataset, tmp_path):
    """一张图都没有的份也建好目录：data.yaml 里的每个路径都存在。"""
    images, samples = demo_dataset
    export_training(samples, assign(samples), tmp_path / "yolo", classes=CLASSES, images=images)
    assert (tmp_path / "yolo" / "test" / "images").is_dir()
    assert (tmp_path / "yolo" / "test" / "labels").is_dir()

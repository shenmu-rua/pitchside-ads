"""测试公共夹具。

测试永远不碰真实工作区（ADR 0005）：需要工作区时使用 workspace 夹具。
它在临时目录里创建工作区，并把环境变量 PITCHSIDE_HOME 指过去；测试结束后环境变量自动恢复。
数据集版本的夹具 dataset_version 训练和评估都要用，D6 从 tests/train/ 挪到这里。
"""

import logging

import pytest
from PIL import Image

from pitchside_ads.common import paths
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.data.convert.export import TRAIN_FORMAT, export_training
from pitchside_ads.data.core.model import Box, Obj, Sample, Split
from pitchside_ads.data.core.version import write_version

CLASSES = ("helmet", "head")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """一个临时工作区，返回它的根目录。"""
    root = tmp_path / "ws"
    monkeypatch.setenv(paths.ENV_HOME, str(root))
    paths.init_workspace(root)
    yield root
    paths.clear_cache()


@pytest.fixture(autouse=True)
def _restore_logging():
    """每个测试结束后恢复日志配置，避免一个测试装上的处理器影响下一个测试。"""
    root = logging.getLogger()
    pkg = logging.getLogger("pitchside_ads")
    saved = (list(root.handlers), root.level, pkg.level)
    yield
    for handler in list(root.handlers):
        if handler not in saved[0]:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(saved[1])
    pkg.setLevel(saved[2])


@pytest.fixture
def dataset_version(workspace):
    """在临时工作区里放一个数据集 helmet 的版本（12 张小图，train 8、val 2、test 2），返回 DatasetVersion。

    训练只关心“有一个核对得过的版本”，所以这里直接写版本，不走数据处理的流程。
    """
    images = workspace / "demo_images"
    images.mkdir()
    samples, parts = [], {}
    for i in range(12):
        sample_id = f"img_{i:02d}.jpg"
        Image.new("RGB", (32, 24), (i * 20, 90, 160)).save(images / sample_id)
        objects = (Obj("helmet", Box(2, 2, 12, 12)), Obj("head", Box(14, 2, 24, 12)))
        samples.append(Sample(sample_id, 32, 24, "labeled", objects))
        parts[sample_id] = "train" if i < 8 else "val" if i < 10 else "test"
    split = Split("manual", {}, parts)

    def build_export(out):
        export_training(samples, split, out / TRAIN_FORMAT, classes=CLASSES, images=images)

    info = {
        "settings": {"classes": list(CLASSES)},
        "created_by": "helmet/data/20261214-090000-0d0d",
        "fingerprints": {"raw": fingerprint_of("raw")},
        "export": {"format": TRAIN_FORMAT, "data_yaml": f"export/{TRAIN_FORMAT}/data.yaml"},
    }
    version, _ = write_version(
        "helmet",
        fingerprint_of("demo"),
        samples=samples,
        split=split,
        info=info,
        build_export=build_export,
    )
    return version

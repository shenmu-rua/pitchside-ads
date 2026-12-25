"""桌面端测试的夹具。没装桌面端（uv sync --all-packages）时，这个目录的测试不收集，运行开头会提示一行。

不能用 pytest.importorskip：在 conftest 里跳过会让整个测试会话报错，核心库的测试也跑不了。
Qt 用 offscreen 平台：没有显示器、没有图形界面的电脑上也能创建窗口、截图。
"""

import importlib.util
import os

import pytest
from PIL import Image

from odplatform.common import paths
from odplatform.common.fingerprint import hash_file
from odplatform.models.card import ModelCard, write_card

INSTALLED = all(importlib.util.find_spec(name) is not None for name in ("PySide6", "odp_desktop"))
if not INSTALLED:
    collect_ignore_glob = ["test_*.py"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_report_header(config):
    """没装桌面端时，在运行开头说一声，免得以为测试都跑了。"""
    return (
        None
        if INSTALLED
        else "桌面端没有安装（uv sync --all-packages）：apps/desktop/tests 的测试没有运行"
    )


@pytest.fixture(scope="session")
def qapp():
    """整个测试过程共用一个 QApplication（Qt 规定一个进程只能有一个），套上桌面端的主题。"""
    from PySide6.QtWidgets import QApplication

    from odp_desktop.theme import apply_theme

    app = QApplication.instance() or QApplication(["odp-desktop-tests"])
    apply_theme(app)
    return app


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """一个临时工作区（和核心库测试的同名夹具一样）。"""
    root = tmp_path / "ws"
    monkeypatch.setenv(paths.ENV_HOME, str(root))
    paths.init_workspace(root)
    yield root
    paths.clear_cache()


@pytest.fixture
def make_model(workspace):
    """造一个模型（只有模型说明和一个假的权重文件）。用法：make_model("20261214-100000-aaaa", thresholds={...})。

    默认用 demo 预测器、阈值 helmet 0.5 与 head 0.5，别名 helmet-prod。
    """

    def make(
        run_id="20261214-100000-aaaa",
        *,
        thresholds=None,
        predictor="demo",
        aliases=("helmet-prod",),
        exports=(),
    ):
        folder = workspace / "runs" / "helmet" / "train" / run_id
        best = folder / "framework" / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"demo weights " + run_id.encode())
        card = ModelCard(
            ref=f"helmet/train/{run_id}", display_name=f"helmet-demo-n-{run_id[:13]}", arch="demo-n", task="detect",
            classes=["helmet", "head"], imgsz=64, dataset="helmet@3f9a1c2b7e4d", dataset_fp="fp1:sha256:5b07",
            metrics={"mAP50": 0.777}, weights={"best": "framework/weights/best.pt", "md5": hash_file(best, "md5")},
            aliases=list(aliases), predictor=predictor,
            thresholds={"helmet": 0.5, "head": 0.5} if thresholds is None else thresholds, exports=list(exports),
        )  # fmt: skip
        write_card(folder, card)
        return card

    return make


@pytest.fixture
def labeled_images(workspace):
    """工作区里 pics/images/ 下 6 张 64×48 的图，pics/labels/ 下对应的 YOLO 标注（每张一个 helmet、一个 head）。"""
    for i in range(6):
        image = workspace / "pics" / "images" / f"cam_{i}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), (i * 40, 90, 160)).save(image)
        label = workspace / "pics" / "labels" / f"cam_{i}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n", encoding="utf-8")
    return workspace / "pics" / "images"

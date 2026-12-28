"""Web 后端测试的夹具。没装 Web 后端（uv sync --all-packages 或 --package pitchside-api）时，这个目录的测试不收集。

不能用 pytest.importorskip：在 conftest 里跳过会让整个测试会话报错，核心库的测试也跑不了（和桌面端同样的做法）。
每个测试一个临时工作区（PITCHSIDE_HOME 指向临时目录）；模型用 demo 预测器，不需要显卡和训练框架。
"""

import importlib.util
import io
import threading
import time

import pytest
from PIL import Image

from pitchside_ads.common import paths
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.card import ModelCard, write_card
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS

INSTALLED = all(
    importlib.util.find_spec(name) is not None for name in ("fastapi", "httpx", "pitchside_api")
)
if not INSTALLED:
    collect_ignore_glob = ["test_*.py"]


def pytest_report_header(config):
    """没装 Web 后端时，在运行开头说一声，免得以为测试都跑了。"""
    return (
        None
        if INSTALLED
        else "Web 后端没有安装（uv sync --all-packages）：apps/api/tests 的测试没有运行"
    )


@PREDICTORS.register(
    "api-stub",
    description="Web 后端测试用：偏红的图给一个 0.9 的 head，其余给一个 0.9 的 helmet；另加一个 0.3 的 head",
)
class StubPredictor:
    """结果一眼就能算出来的预测器：测试违规判定、阈值过滤、预测是否串行。

    active、peak 记录同一时间有几张图在 predict 里：串行时 peak 永远是 1。
    """

    active = 0
    peak = 0
    calls = 0
    guard = threading.Lock()

    def __init__(self, model, *, conf: float = 0.25, delay: float = 0.0):
        self.conf, self.delay = conf, delay

    def predict(self, images):
        cls = type(self)
        with cls.guard:
            cls.active += 1
            cls.peak = max(cls.peak, cls.active)
            cls.calls += 1
        try:
            time.sleep(self.delay or 0.01)
            results = []
            for image in images:
                picture = image if isinstance(image, Image.Image) else Image.open(image)
                r, g, b = picture.convert("RGB").resize((1, 1)).getpixel((0, 0))
                main = "head" if r > max(g, b) else "helmet"
                found = [Detection(main, 0.9, 4, 4, 20, 20), Detection("head", 0.3, 30, 10, 40, 20)]
                results.append([d for d in found if d.score >= self.conf])
            return results
        finally:
            with cls.guard:
                cls.active -= 1

    @classmethod
    def reset(cls):
        cls.active = cls.peak = cls.calls = 0


def _image_bytes(color=(200, 30, 30), size=(64, 48), fmt="JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def image_bytes():
    """造一张纯色图的字节：image_bytes(颜色, 尺寸, 格式)。偏红的图在 api-stub 预测器下会有 head（违规）。"""
    return _image_bytes


@pytest.fixture
def stub():
    """api-stub 预测器的类：看它记下的调用次数、同时在预测的最多几张。"""
    StubPredictor.reset()
    return StubPredictor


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
        metrics=None,
    ):
        folder = workspace / "runs" / "helmet" / "train" / run_id
        best = folder / "framework" / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"demo weights " + run_id.encode())
        card = ModelCard(
            ref=f"helmet/train/{run_id}", display_name=f"helmet-demo-n-{run_id[:13]}", arch="demo-n", task="detect",
            classes=["helmet", "head"], imgsz=64, dataset="helmet@3f9a1c2b7e4d", dataset_fp="fp1:sha256:5b07",
            metrics={"mAP50": 0.777} if metrics is None else metrics,
            weights={"best": "framework/weights/best.pt", "md5": hash_file(best, "md5")},
            aliases=list(aliases), predictor=predictor,
            thresholds={"helmet": 0.5, "head": 0.5} if thresholds is None else thresholds,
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


@pytest.fixture
def stub_model(make_model):
    """一个用 api-stub 预测器的模型：阈值 helmet 0.2、head 0.5（0.3 的 head 由核心库按阈值过滤掉）。"""
    return make_model(predictor="api-stub", thresholds={"helmet": 0.2, "head": 0.5})


@pytest.fixture
def dataset_config(workspace):
    """数据集 helmet 的配置：带中文显示名。"""
    path = workspace / "configs" / "datasets" / "helmet.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "name: helmet\nsource: {format: yolo, dir: helmet}\nclasses: [helmet, head]\n"
        "display_names: {helmet: 已戴安全帽, head: 未戴安全帽}\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def client(workspace):
    """启动好的后端（lifespan 已执行）。需要模型的测试先调用 make_model，再用这个夹具。"""
    from fastapi.testclient import TestClient

    from pitchside_api.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client

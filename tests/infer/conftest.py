"""推理模块测试的夹具：假的 OpenCV；一个 demo 模型和一批带标注的图片。"""

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.card import ModelCard, write_card


@pytest.fixture
def fake_cv2(monkeypatch):
    """假的 cv2：VideoWriter、imshow、waitKey 记下调用（D8 第 4 步加入）；VideoCapture 打开任何“存在的路径”（或摄像头编号、网址），每帧是一张 8×6 的纯色图，
    颜色的值就是它在视频里的帧号；共 state["frames"] 帧，每秒 state["fps"] 帧。
    state["opens"] 记下每次打开的来源；state["fail_after"] 设成 n 时，读到第 n 帧就“断线”。"""
    state = {"frames": 30, "fps": 10.0, "opens": [], "fail_after": None, "set": {}}

    class VideoCapture:
        def __init__(self, source, *args):
            state["opens"].append(source)
            self.source, self.pos, self.opened = source, 0, True
            if isinstance(source, str) and not source.startswith(("rtsp://", "http://")):
                self.opened = Path(source).is_file()

        def isOpened(self):
            return self.opened

        def get(self, prop):
            return {
                module.CAP_PROP_FPS: state["fps"],
                module.CAP_PROP_POS_FRAMES: float(self.pos),
            }.get(prop, 0.0)

        def set(self, prop, value):
            state["set"][prop] = value
            if prop == module.CAP_PROP_POS_MSEC:
                self.pos = round(value / 1000 * state["fps"])
            return True

        def read(self):
            if self.pos >= state["frames"] or (
                state["fail_after"] is not None and self.pos >= state["fail_after"]
            ):
                return False, None
            frame = np.full((6, 8, 3), self.pos % 256, dtype=np.uint8)
            self.pos += 1
            return True, frame

        def release(self):
            self.opened = False

    class VideoWriter:
        def __init__(self, path, fourcc, fps, size):
            state["writer"] = {
                "path": path,
                "fourcc": fourcc,
                "fps": fps,
                "size": size,
                "frames": [],
                "released": False,
            }

        def write(self, image):
            state["writer"]["frames"].append(image.shape)

        def release(self):
            state["writer"]["released"] = True

    state["keys"] = []  # waitKey 依次返回的按键；空了就返回 -1（没有按键）
    state["shown"] = []

    module = types.ModuleType("cv2")
    module.__spec__ = importlib.machinery.ModuleSpec("cv2", None)
    module.VideoCapture = VideoCapture
    module.CAP_PROP_POS_MSEC, module.CAP_PROP_POS_FRAMES, module.CAP_PROP_FPS = 0, 1, 5
    module.CAP_PROP_FRAME_WIDTH, module.CAP_PROP_FRAME_HEIGHT = 3, 4
    module.COLOR_BGR2RGB, module.COLOR_RGB2BGR = 4, 4
    module.cvtColor = lambda image, code: np.ascontiguousarray(image[:, :, ::-1])
    module.VideoWriter = VideoWriter
    module.VideoWriter_fourcc = lambda *chars: "".join(chars)
    module.imshow = lambda title, image: state["shown"].append((title, image.shape))
    module.waitKey = lambda ms: state["keys"].pop(0) if state["keys"] else -1
    module.destroyWindow = lambda title: state.setdefault("destroyed", []).append(title)
    monkeypatch.setitem(sys.modules, "cv2", module)
    return state


@pytest.fixture
def demo_model(workspace):
    """一个用 demo 预测器的模型，阈值 helmet 0.5、head 0.5。返回模型说明。"""
    folder = workspace / "runs" / "helmet" / "train" / "20261214-100000-aaaa"
    best = folder / "framework" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"demo weights")
    card = ModelCard(
        ref="helmet/train/20261214-100000-aaaa", display_name="helmet-demo-n-20261214-1000", arch="demo-n", task="detect",
        classes=["helmet", "head"], imgsz=640, dataset="helmet@3f9a1c2b7e4d", dataset_fp="fp1:sha256:5b07", metrics={},
        weights={"best": "framework/weights/best.pt", "md5": hash_file(best, "md5")}, predictor="demo",
        thresholds={"helmet": 0.5, "head": 0.5},
    )  # fmt: skip
    write_card(folder, card)
    return card


@pytest.fixture
def labeled_images(workspace):
    """工作区里 pics/images/ 下 4 张 64×48 的图，pics/labels/ 下对应的 YOLO 标注（每张一个 helmet、一个 head）。"""
    for i in range(4):
        image = workspace / "pics" / "images" / f"cam_{i}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), (i * 40, 90, 160)).save(image)
        label = workspace / "pics" / "labels" / f"cam_{i}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n", encoding="utf-8")
    return workspace / "pics" / "images"

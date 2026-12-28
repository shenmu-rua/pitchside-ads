"""语义融合冒烟使用临时权重和小网络，覆盖两种相位，不需要本机数据或显卡。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models import board_context, board_union, dino_features
from pitchside_ads.train.registry import TRAINERS

smoke = run_path(str(Path(__file__).resolve().parents[2] / "scripts/smoke_board_context.py"))


def test_device_matrix_and_invalid_devices():
    assert smoke["_cases"]("1") == ((False, 544, 960, 476, 840), (True, 864, 1536, 504, 896))
    assert smoke["_cases"]("cpu") == ((False, 64, 96, 56, 84), (True, 96, 160, 56, 98))
    for device in ["", "0,1", "-1", "cuda", "cpu:0"]:
        result = CliRunner().invoke(smoke["main"], ["--device", device])
        assert result.exit_code and "单个显卡" in result.output


@pytest.mark.parametrize("changed", ["pretrained", "semantic"])
def test_pretrained_digest_checked_before_initialization(tmp_path, monkeypatch, changed):
    files = {"pretrained": tmp_path / "test.pt", "semantic": tmp_path / "test.bin"}
    for key, file in files.items():
        file.write_bytes(key.encode())
    check = smoke["_inputs"]
    monkeypatch.setitem(check.__globals__, "YOLO_SHA256", hash_file(files["pretrained"]))
    monkeypatch.setattr(dino_features, "SHA256", hash_file(files["semantic"]))
    trainer = SimpleNamespace(input_files=lambda: files)
    assert check(trainer)[changed] == hash_file(files[changed])
    files[changed].write_bytes(b"changed")
    with pytest.raises(ConfigError, match="SHA-256"):
        check(trainer)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    pytest.importorskip("ultralytics")
    nn = torch.nn
    trainer = TRAINERS.get("board-context")(fusion=True)
    yolo, dino = tmp_path / "local.pt", tmp_path / "semantic.bin"
    yolo.write_bytes(b"local")
    dino.write_bytes(b"reader")
    monkeypatch.setattr(trainer, "input_files", lambda: {"pretrained": yolo, "semantic": dino})
    monkeypatch.setattr(dino_features, "N_BYTES", dino.stat().st_size)
    monkeypatch.setattr(dino_features, "PARAMETERS", 1)
    monkeypatch.setattr(dino_features, "SHA256", hash_file(dino))
    monkeypatch.setattr(board_context, "SHA256", hash_file(dino))
    monkeypatch.setattr(dino_features, "read_pretrained", lambda path: {"scale": torch.ones(1)})

    class Local(nn.Module):
        def __init__(self, pretrained):
            super().__init__()
            self.encoder = nn.Conv2d(3, 24, 3, stride=2, padding=1)
            self.detail = nn.Sequential(nn.Conv2d(24, 1, 1))

        def forward(self, x, *, residual=None):
            x = self.encoder(x.contiguous())
            if residual is not None:
                x = x + nn.functional.interpolate(residual[:, :24], size=x.shape[-2:])
            x = self.detail(x)
            if x.shape[1] == 4:
                return nn.functional.pixel_shuffle(x, 2)[:, 0]
            return nn.functional.interpolate(x, scale_factor=2)[:, 0]

    class Reader(nn.Module):
        def __init__(self, features, *, stride):
            super().__init__()
            self.scale = nn.Parameter(features["scale"], requires_grad=False)
            self.stride = stride
            self.eval()

        def train(self, mode=True):
            return super().train(False)

        def forward(self, x):
            h, w = dino_features.patch_size(*x.shape[-2:], self.stride)
            x = nn.functional.interpolate(x, size=(h // 14, w // 14)) * self.scale
            return tuple(x[:, i : i + 1].expand(-1, 384, -1, -1) for i in (0, 1))

    monkeypatch.setattr(board_union, "build_network", Local)
    monkeypatch.setattr(board_context, "build_network", Local)
    monkeypatch.setattr(board_context, "frozen_reader", Reader)
    return trainer


@pytest.mark.parametrize("case", smoke["_cases"]("cpu"))
def test_actual_optimizer_and_offline_reload(tiny, tmp_path, case):
    result = smoke["_exercise"](tiny, 42, "cpu", case, tmp_path)
    assert result["initial"]["fp32"]["zero_max_abs"] == 0
    assert result["initial"]["fp32"]["active_max_abs"] > 0
    assert result["context"]["semantic_shape"] == list(case[-2:])
    assert result["peak_allocated_bytes"] is None
    assert result["batch"] == 4 and result["updates"] == 2
    assert all(min(row.values()) > 0 for row in result["grad_norms"])
    assert result["probability"]["max_abs"] == 0


def test_unfrozen_reader_blocks_step(tiny, tmp_path, monkeypatch):
    initialize = tiny.initialize

    def wrong(args):
        net, arch, objective = initialize(args)
        net.reader.requires_grad_(True)
        return net, arch, objective

    monkeypatch.setattr(tiny, "initialize", wrong)
    with pytest.raises(ConfigError, match="语义冻结"):
        smoke["_exercise"](tiny, 42, "cpu", smoke["_cases"]("cpu")[0], tmp_path)
    assert not (tmp_path / "weights/best.pt").exists()

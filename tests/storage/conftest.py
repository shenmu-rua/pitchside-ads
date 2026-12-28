"""全合成 v3 发布、独立训练副本及模拟实验记录。"""

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pitchside_ads.common import paths
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.data.convert.export import export_training
from pitchside_ads.data.core.fingerprints import processed_fingerprint
from pitchside_ads.data.core.model import Sample, Split
from pitchside_ads.data.core.version import write_version


@pytest.fixture
def copies(monkeypatch):
    # 缩短 Windows 测试路径。所有文件都位于本次新建的临时目录内。
    with tempfile.TemporaryDirectory(prefix="s-") as temp:
        ws = Path(temp)
        paths.init_workspace(ws)
        monkeypatch.setenv(paths.ENV_HOME, str(ws))
        raw = ws / "data/raw/board"
        raw.mkdir(parents=True)
        samples = []
        assignments = {}
        for i, part in enumerate(("train", "val", "test")):
            name = f"{part}/shot{i}.png"
            image = raw / name
            image.parent.mkdir()
            Image.new("RGB", (64, 32), (i * 64, 28, 72)).save(image)
            samples.append(Sample(name, 64, 32, "no_objects"))
            assignments[name] = part
        split = Split("manual", {}, assignments)
        settings = {"classes": ["board"], "task": "segment"}
        source = fingerprint_of("synthetic")

        def build(dest):
            export_training(
                samples, split, dest / "yolo", classes=("board",), images=raw, task="segment"
            )

        version, _ = write_version(
            "board",
            processed_fingerprint(source, settings, 3),
            samples=samples,
            split=split,
            info={
                "settings": settings,
                "pipeline_version": 3,
                "fingerprints": {"raw": source},
                "export": {"format": "yolo", "data_yaml": "export/yolo/data.yaml"},
            },
            build_export=build,
        )
        quality = version.path / "quality.json"
        write_json(quality, {"synthetic": True})
        record = read_json(version.path / "dataset.json")
        record["fingerprints"]["quality"] = hash_file(quality)
        write_json(version.path / "dataset.json", record)
        fp = record["fingerprints"]["dataset"]
        reference = f"board@{version.version}"
        export = version.path / "export/yolo"
        ids = [f"20261226-110000-f{i:03}" for i in range(3)]
        runs = []
        for i, rid in enumerate(ids):
            base = paths.run_dir("train", rid, "board")
            base.mkdir(parents=True)
            ref = f"board/train/{rid}"
            write_json(
                base / "run.json",
                {
                    "status": "succeeded",
                    "stage": "train",
                    "dataset": "board",
                    "run_id": rid,
                    "ref": ref,
                    "inputs": {"dataset": reference, "dataset_fp": fp},
                },
            )
            write_json(
                base / "model.json",
                {
                    "dataset": reference,
                    "dataset_fp": fp,
                    "simulated": False,
                    "aliases": [],
                    "ref": ref,
                    "metrics": {"iou": 0.6 + i / 10},
                    "task": "segment",
                    "arch": "fixture",
                    "imgsz": 640,
                    "weights": {"best": "framework/best.pt"},
                    "classes": ["board"],
                    "exports": [],
                    "thresholds": {},
                },
            )
            (base / "framework").mkdir()
            (base / "framework/best.pt").write_bytes(b"synthetic checkpoint")
            (base / "metrics.csv").write_bytes(b"iou\n0.7\n")
            (base / "config.yaml").write_text("fixture: true\n", encoding="utf-8")
            shutil.copytree(export, base / "data")
            (base / "data/train/labels.cache").write_bytes(b"cache")
            (base / "data/train/images/extra.npy").write_bytes(b"must stay")
            for f in (base / "data").rglob("*.png"):
                os.utime(f, ns=(1700000000000000000 + i * 1000,) * 2)
            runs.append(base)
        yield SimpleNamespace(
            ws=ws,
            ids=ids,
            runs=runs,
            ref=reference,
            export=export,
            raw=raw,
            one=Path("train/images/train/shot0.png"),
            version=version,
        )
        paths.clear_cache()

"""模型模块测试的夹具：在临时工作区里放几个“训练好的模型”。"""

import pytest

from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.card import ModelCard, write_card


@pytest.fixture
def make_model(workspace):
    """造一个模型：运行目录、权重文件和模型说明。用法：make_model("20261214-103012-a7c1", mAP50=0.8)。"""

    def make(
        run_id: str, *, dataset: str = "helmet@3f9a1c2b7e4d", weights: bool = True, **metrics
    ) -> ModelCard:
        name = dataset.split("@")[0]
        folder = workspace / "runs" / name / "train" / run_id
        best = folder / "framework" / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(f"weights of {run_id}".encode())
        card = ModelCard(
            ref=f"{name}/train/{run_id}",
            display_name=f"{name}-demo-n-{run_id[:13]}",
            arch="demo-n",
            task="detect",
            classes=["helmet", "head"],
            imgsz=640,
            dataset=dataset,
            dataset_fp="fp1:sha256:5b0712",
            metrics=metrics,
            weights={"best": "framework/weights/best.pt", "md5": hash_file(best, "md5")},
        )
        write_card(folder, card)
        if not weights:
            best.unlink()
        return card

    return make

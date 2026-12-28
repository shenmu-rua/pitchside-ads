"""导出器表：导出先写临时目录、成功才移入；失败不留半个文件；只导出声明能处理的模型。"""

import pytest

from pitchside_ads.models.card import write_card
from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.exporter import EXPORTERS, Exported, ExportError, run_export


@pytest.fixture
def fake_exporter(monkeypatch):
    """临时登记一个导出器 fake：把一段文字写成 model-<imgsz>.fake；broken=True 时写到一半抛错。"""
    monkeypatch.setattr(EXPORTERS, "_entries", dict(EXPORTERS._entries))

    @EXPORTERS.register("fake", description="演示用", accepts=("ultralytics",))
    class Fake:
        def __init__(self, model, *, imgsz: int = 640, broken: bool = False):
            self.imgsz, self.broken = imgsz, broken

        def export(self, out):
            path = out / f"model-{self.imgsz}.fake"
            path.write_text("导出的模型", encoding="utf-8")
            if self.broken:
                raise RuntimeError("导出到一半失败了")
            return Exported(path, {"imgsz": self.imgsz}, {"fake": "1.0"})

    return Fake


def ultralytics_model(make_model):
    """一个“用 Ultralytics 训练的”模型（只改模型说明里的预测器）。"""
    card = make_model("20261214-100000-aaaa")
    entry = find_model(card.ref)
    entry.card.predictor = "ultralytics"
    write_card(entry.dir, entry.card)
    return find_model(card.ref)


def test_export_lands_in_exports_and_is_recorded(make_model, fake_exporter):
    """导出成功：文件移进 exports/，临时目录不留；模型说明里多一条记录。"""
    entry = ultralytics_model(make_model)
    record = run_export(entry, "fake", imgsz=320)
    assert record["file"] == "exports/model-320.fake" and (entry.dir / record["file"]).is_file()
    assert [p.name for p in (entry.dir / "exports").iterdir()] == ["model-320.fake"]
    assert find_model(entry.card.ref).card.exports == [record]
    assert record["params"] == {"imgsz": 320} and record["tools"] == {"fake": "1.0"}


def test_failed_export_leaves_nothing_behind(make_model, fake_exporter):
    """导出到一半失败：exports/ 下什么都不留，模型说明不变。"""
    entry = ultralytics_model(make_model)
    with pytest.raises(RuntimeError):
        run_export(entry, "fake", broken=True)
    assert list((entry.dir / "exports").iterdir()) == []
    assert find_model(entry.card.ref).card.exports == []


def test_only_models_the_exporter_accepts(make_model, fake_exporter):
    """demo 训练的模型（或者没有写预测器的模型）不能导出：说清楚原因。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    with pytest.raises(ExportError) as info:
        run_export(entry, "fake")
    assert "只能导出 ultralytics" in info.value.message

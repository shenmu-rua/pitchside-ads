"""模型说明：列出、筛选模型要用的信息；不认识的字段忽略。"""

from pitchside_ads.models.card import ModelCard, display_name_of, read_card, write_card

CARD = ModelCard(
    ref="helmet/train/20261214-103012-a7c1",
    display_name="helmet-yolo11n-20261214-1030",
    arch="yolo11n",
    task="detect",
    classes=["helmet", "head"],
    imgsz=640,
    dataset="helmet@3f9a1c2b7e4d",
    dataset_fp="fp1:sha256:5b0712",
    metrics={"mAP50": 0.912, "mAP50-95": 0.604},
    weights={"best": "framework/weights/best.pt", "md5": "9b1f4c"},
)


def test_card_round_trips(tmp_path):
    """写进 model.json 再读回来，完全一致；以后阶段新增的字段，旧代码读的时候忽略。"""
    write_card(tmp_path, CARD)
    assert read_card(tmp_path) == CARD
    assert ModelCard.from_dict({**CARD.to_dict(), "exports": []}) == CARD


def test_display_name_is_generated():
    """显示名自动生成：数据集-架构-日期-时分。"""
    assert (
        display_name_of("helmet", "yolo11n", "20261214-103012-a7c1")
        == "helmet-yolo11n-20261214-1030"
    )

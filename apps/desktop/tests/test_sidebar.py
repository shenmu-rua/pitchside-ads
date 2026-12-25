"""设置栏：模型列表来自模型说明；不能用的模型、后端灰掉；界面上的选择与设置往返一致。"""

from PySide6.QtCore import Qt

from odp_desktop.settings import DesktopSettings
from odp_desktop.sources import check_choice, source_part
from odp_desktop.widgets.sidebar import SideBar
from odplatform.infer.config import parse_infer_config


def test_sidebar_lists_models_and_disables_unusable_ones(qapp, make_model):
    """两个模型：有阈值的能选，默认选中它；没有阈值的灰掉，提示写在悬停里。"""
    make_model("20261214-100000-aaaa")
    make_model("20261214-110000-bbbb", thresholds={}, aliases=())
    bar = SideBar()
    bar.refresh_models()
    assert bar.model.count() == 2
    item = bar.model.model().item(0)  # 新的在前：没有阈值的那个
    assert not item.isEnabled() and "推理阈值" in bar.model.itemData(0, Qt.ItemDataRole.ToolTipRole)
    assert bar.model.currentData() == "helmet/train/20261214-100000-aaaa"
    assert bar.facts["阈值"].full_text() == "helmet 0.5，head 0.5"
    assert [bar.alert_class.itemData(i) for i in range(bar.alert_class.count())] == [
        "helmet",
        "head",
    ]


def test_sidebar_round_trips_settings(qapp, make_model):
    """把设置填进界面，再读出来：一样。"""
    make_model()
    settings = DesktopSettings(model="helmet/train/20261214-100000-aaaa", backend="demo", source="folder", folder="pics",
                               alert_class="head", alert_frames=4, cooldown_s=5.0, save_results=True)  # fmt: skip
    bar = SideBar()
    bar.apply(settings)
    assert bar.collect(DesktopSettings()) == settings


def test_choices_become_a_valid_infer_config(workspace):
    """界面上的选择拼成推理配置的 source 段，核心库能读；没填路径时开始前就提示。"""
    for settings in (
        DesktopSettings(source="folder", folder="pics"),
        DesktopSettings(source="camera", camera=1, width=1280, height=720),
    ):
        config = parse_infer_config(
            {"source": source_part(settings), "model": "m"}, name="desktop", where="桌面端"
        )
        assert config.source.type == settings.source
    assert source_part(DesktopSettings(source="camera")) == {
        "type": "camera",
        "params": {"device": 0},
    }
    assert check_choice(DesktopSettings(source="folder")) == "请先填写图片文件夹"

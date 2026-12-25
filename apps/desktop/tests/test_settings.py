"""设置：保存在 var/desktop/settings.json；读写往返一致；文件坏了用默认值并说明。"""

from odp_desktop.settings import DesktopSettings, load_settings, save_settings, settings_path


def test_settings_round_trip_in_var(workspace):
    """保存再读回来完全一致；文件在受保护的 var/ 区域里。"""
    settings = DesktopSettings(
        model="helmet/train/1", source="video", video="v.mp4", alert_frames=5, save_results=True
    )
    save_settings(settings)
    assert settings_path() == workspace / "var" / "desktop" / "settings.json"
    assert load_settings() == (settings, None)


def test_missing_file_means_defaults(workspace):
    """第一次打开：没有设置文件，用默认值，不算问题。"""
    assert load_settings() == (DesktopSettings(), None)


def test_broken_file_falls_back_to_defaults(workspace):
    """文件坏了：用默认值，并说明原因；不崩溃。不认识的字段忽略。"""
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("{不是 JSON", encoding="utf-8")
    settings, problem = load_settings()
    assert settings == DesktopSettings() and "默认设置" in problem
    path.write_text('{"alert_frames": 7, "from_the_future": 1}', encoding="utf-8")
    assert load_settings() == (DesktopSettings(alert_frames=7), None)

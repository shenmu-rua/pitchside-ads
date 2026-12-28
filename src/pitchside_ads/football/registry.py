"""业务插件独立发现。未接入算法时不注册虚假实现。"""

from pitchside_ads.common.registry import Registry, import_all

STAGES = Registry("足球场边广告栏处理阶段")
import_all("pitchside_ads.football.plugins", into=STAGES)

"""业务插件独立发现。未接入算法时不注册虚假实现。"""

from odplatform.common.registry import Registry, import_all

STAGES = Registry("足球场边广告栏处理阶段")
import_all("odplatform.football.plugins", into=STAGES)

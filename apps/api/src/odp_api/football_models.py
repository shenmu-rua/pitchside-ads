"""本机服务兼容入口。模型核验和预测器创建由足球核心库完成。"""

from odplatform.football.model_sources import FootballModels, LoadedModels

__all__ = ["FootballModels", "LoadedModels"]

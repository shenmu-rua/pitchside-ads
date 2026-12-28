"""Pitchside Ads Web 后端（D9）：上传检测、批量检测、历史与统计。

只是核心库外面的又一个薄壳，和命令行 pitchside、桌面端平级：接收上传、调用核心库检测、把结果记进 var/api/ 下的数据库，
检测逻辑一行都不在这里（ADR 0031、0033）。
"""

from importlib.metadata import version

__version__ = version("pitchside-api")

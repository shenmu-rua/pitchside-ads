"""
命令行入口层

pyproject.toml 里面的 pitchside = 'pitchside_ads.cli:cli' 指向这里导出的cli
"""

from pitchside_ads.cli.app import cli

__all__ = ["cli"]

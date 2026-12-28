"""
支持 python -m pitchside_ads 与 pitchside 命令等价

在 pitchside命令找不到时，会调用 python -m pitchside_ads 作为备用入口
"""

from pitchside_ads.cli import cli

if __name__ == "__main__":
    cli(prog_name="pitchside")

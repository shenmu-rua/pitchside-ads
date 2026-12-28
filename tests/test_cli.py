"""命令行的基本行为。"""

import subprocess
import sys

from click.testing import CliRunner

from pitchside_ads import __version__
from pitchside_ads.cli import app, cli


def test_version():
    """pitchside --version 输出“pitchside 版本号”。"""
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"pitchside {__version__}"


def test_short_version_flag():
    """-V 是 --version 的简写。"""
    result = CliRunner().invoke(cli, ["-V"])
    assert result.output.strip() == f"pitchside {__version__}"


def test_python_m_is_equivalent():
    """python -m pitchside_ads 与 pitchside 等价。"""
    result = subprocess.run(
        [sys.executable, "-m", "pitchside_ads", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"pitchside {__version__}"


def test_init_command(tmp_path, monkeypatch):
    """pitchside init 在 PITCHSIDE_HOME 指向的目录创建工作区。"""
    root = tmp_path / "ws"
    monkeypatch.setenv("PITCHSIDE_HOME", str(root))
    result = CliRunner().invoke(cli, ["init"])
    assert result.exit_code == 0
    assert (root / "pitchside-workspace.yaml").is_file()
    assert "新建 runs/" in result.output


def test_broken_subcommand_does_not_break_others(monkeypatch):
    """某个子命令的模块坏了：只有它不可用，其余命令照常工作。"""
    monkeypatch.setitem(app.LAZY_COMMANDS, "broken", "pitchside_ads.no_such_module:cmd")
    runner = CliRunner()
    assert runner.invoke(cli, ["--help"]).exit_code == 0
    result = runner.invoke(cli, ["broken"])
    assert result.exit_code == 1
    assert "加载失败" in result.stderr
    assert runner.invoke(cli, ["--version"]).exit_code == 0

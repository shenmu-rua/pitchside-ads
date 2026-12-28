"""pitchside registry：查看注册表、从代码生成配置模板、核对配置与代码。"""

import yaml
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.data.validate.registry import CHECKS


def invoke(*args):
    return CliRunner().invoke(cli, ["registry", *args])


def test_list_shows_tables_and_entries(workspace):
    """不给表名时列出全部注册表；给出时列出每一项的说明、代价与关口、参数。"""
    tables = invoke("list")
    assert tables.exit_code == 0 and "checks" in tables.stdout and "splitters" in tables.stdout
    checks = invoke("list", "checks")
    assert (
        "readable" in checks.stdout
        and "重，前置" in checks.stdout
        and '{"min_size": 2.0}' in checks.stdout
    )


def test_unknown_table_suggests_the_closest(workspace):
    """表名写错：提示最相近的表名。"""
    result = invoke("list", "check")
    assert result.exit_code == 1 and "是不是想写 checks" in result.stderr


def test_scaffold_output_is_a_valid_config_section(workspace):
    """scaffold 生成的模板就是合法的配置：原样交给注册表挑选，全部启用、参数正确。"""
    result = invoke("scaffold", "checks")
    section = yaml.safe_load(result.stdout)["checks"]
    assert set(section) == set(CHECKS.names())
    assert [name for name, _ in CHECKS.select(section, where="模板").chosen] == CHECKS.names()


def test_check_lists_every_mismatch(workspace, write_config):
    """对账：检查项名、参数名、停用原因、划分参数、清洗代码，写错的地方一次列全，退出码 1。"""
    write_config(
        "helmet",
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
        "split: {params: {ratio: [0.8, 0.1, 0.1]}}\n"
        "checks: {boxs: {}, labels: {enabled: false}, boxes: {params: {min_sise: 1}}}\n"
        "clean: {drop_sample: [unreadble]}\n",
    )
    result = invoke("check", "helmet")
    assert result.exit_code == 1 and "共 5 处" in result.stderr
    for text in (
        "是不是想写 boxes",
        "停用必须写原因",
        "min_sise",
        "是不是想写 ratios",
        "是不是想写 unreadable",
    ):
        assert text in result.stdout


def test_check_passes_a_good_config(workspace, write_config):
    """配置与代码一致：退出码 0，并提示哪些检查项按默认参数启用。"""
    write_config(
        "helmet", "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
    )
    result = invoke("check", "helmet")
    assert (
        result.exit_code == 0
        and "与代码一致" in result.stdout
        and "按默认参数启用" in result.stdout
    )

"""注册表第一版：按名字登记与查找，重名报错，查不到时提示最相近的名字。"""

from typing import Literal

import pytest

from pitchside_ads.common.errors import ConfigError, InvalidNameError, NotRegisteredError
from pitchside_ads.common.registry import Registry, import_all


def make_demo():
    """一张演示用的表，登记 voc 和 coco 两项。"""
    demo = Registry("读取器")

    @demo.register("voc", description="Pascal VOC")
    def demo_voc():
        return "voc"

    @demo.register("coco", description="COCO JSON")
    def demo_coco():
        return "coco"

    return demo


def test_register_and_get():
    """登记之后按名字取出，装饰器原样返回函数。"""
    demo = make_demo()
    assert demo.get("voc")() == "voc"
    assert demo.names() == ["coco", "voc"]
    assert "coco" in demo and len(demo) == 2


def test_entry_keeps_description_and_origin():
    """每一项记下说明和定义位置。"""
    entry = make_demo().entry("voc")
    assert entry.description == "Pascal VOC"
    assert "demo_voc" in entry.origin and "第" in entry.origin


def test_unknown_name_suggests_closest():
    """查不到时提示最相近的名字，并列出全部可选项。"""
    with pytest.raises(NotRegisteredError) as info:
        make_demo().get("cocoo")
    assert "cocoo" in info.value.message
    assert "是不是想写 coco" in info.value.hint
    assert "coco、voc" in info.value.hint


def test_unknown_name_without_close_match_lists_choices():
    """完全猜不到时，只列出可选项。"""
    with pytest.raises(NotRegisteredError) as info:
        make_demo().get("labelme")
    assert "是不是" not in info.value.hint
    assert "coco、voc" in info.value.hint


def test_duplicate_name_reports_both_places():
    """两处代码登记同一个名字：报错，并指出两处定义的位置。"""
    demo = make_demo()
    with pytest.raises(ValueError) as info:

        @demo.register("voc", description="另一个 VOC")
        def another_voc():
            return "other"

    assert "demo_voc" in str(info.value) and "another_voc" in str(info.value)


def test_same_function_registered_again_is_not_duplicate():
    """同一处代码重复执行（比如模块被重新导入）不算重名。"""
    demo = Registry("读取器")

    def read_x():
        return "x"

    demo.register("x", description="演示")(read_x)
    demo.register("x", description="演示")(read_x)
    assert demo.names() == ["x"]


def test_name_and_description_are_checked():
    """名字要符合命名规则，说明不能为空。"""
    demo = Registry("读取器")
    with pytest.raises(InvalidNameError):
        demo.register("VOC", description="大写不行")
    with pytest.raises(ValueError):
        demo.register("voc", description="  ")


def test_import_all_imports_every_module(tmp_path, monkeypatch):
    """import_all 导入包下面的每个模块：新增一个文件就会被导入，不用改任何清单。"""
    pkg = tmp_path / "demo_plugins"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "alpha.py").write_text("LOADED = True\n", encoding="utf-8")
    (pkg / "beta.py").write_text("LOADED = True\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert import_all("demo_plugins") == ["demo_plugins.alpha", "demo_plugins.beta"]


# ---------------------------------------------------------------- 第二版：参数写在函数签名里
def make_methods():
    """一张演示用的“方法表”：参数写在 * 之后，类型标注就是类型，默认值就是配置的默认值。"""
    methods = Registry("划分方法")

    @methods.register("demo", description="演示")
    def demo(
        samples,
        *,
        ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        mode: Literal["parent_dir", "regex"] = "parent_dir",
        seed: int = 0,
        pattern: str | None = None,
    ):
        return samples

    @methods.register("needs", description="有一个必须写的参数")
    def needs(samples, *, column: str):
        return samples

    return methods


def test_params_come_from_the_signature():
    """* 之后的参数归配置管，* 之前的由平台传入。"""
    params = make_methods().params("demo")
    assert [p.name for p in params] == ["ratios", "mode", "seed", "pattern"]
    assert params[0].type_text == "tuple[float, float, float]" and params[0].default == (
        0.8,
        0.1,
        0.1,
    )


def test_check_params_fills_defaults_and_converts():
    """没写的参数用默认值；YAML 读出的列表转成元组，整数转成小数。"""
    checked = make_methods().check_params(
        "demo", {"ratios": [0.7, 0.2, 0.1], "seed": 3}, where="cfg › params"
    )
    assert checked == {"ratios": (0.7, 0.2, 0.1), "mode": "parent_dir", "seed": 3, "pattern": None}
    assert make_methods().check_params("demo", {"ratios": [1, 0, 0]}, where="x")["ratios"] == (
        1.0,
        0.0,
        0.0,
    )


def test_unknown_param_suggests_the_closest():
    """参数名写错：报出位置，提示最相近的参数名，并列出全部可写的参数。"""
    with pytest.raises(ConfigError) as info:
        make_methods().check_params("demo", {"ratio": [0.8, 0.1, 0.1]}, where="cfg › split.params")
    assert info.value.message.startswith("cfg › split.params：")
    assert "是不是想写 ratios" in info.value.hint


@pytest.mark.parametrize(
    ("given", "text"),
    [
        ({"seed": "1"}, "seed"),
        ({"ratios": [0.8, 0.2]}, "应有 3 项"),
        ({"seed": True}, "seed"),
        ({"mode": "parent"}, "是不是想写 parent_dir"),
    ],
)
def test_wrong_values_say_where_and_how(given, text):
    """类型不对、个数不对、可选值写错：报出“位置 › 参数”，提示怎么改。"""
    with pytest.raises(ConfigError) as info:
        make_methods().check_params("demo", given, where="cfg")
    assert text in info.value.message + info.value.hint


def test_required_param_must_be_written():
    """没有默认值的参数：配置里必须写，提示参数的类型。"""
    with pytest.raises(ConfigError, match="缺少参数“column”"):
        make_methods().check_params("needs", {}, where="cfg")


def test_template_comes_from_the_signature():
    """参数模板直接从签名生成：必须写的参数值为 None。"""
    methods = make_methods()
    assert methods.template("demo") == {
        "ratios": (0.8, 0.1, 0.1),
        "mode": "parent_dir",
        "seed": 0,
        "pattern": None,
    }
    assert methods.template("needs") == {"column": None}


# ---------------------------------------------------------------- 第三版：附加信息、挑选、聚合执行、隔离导入、对账
def make_checks():
    """一张演示用的“检查项表”：聚合执行；登记的是类，参数在 __init__ 的签名里。"""
    checks = Registry("检查项", mode="collect")

    @checks.register("boxes", description="框越界", cost="light")
    class Boxes:
        def __init__(self, *, min_size: float = 2):
            self.min_size = min_size

    @checks.register("readable", description="图片能解码", cost="heavy")
    class Readable:
        pass

    return checks


def test_meta_and_class_params():
    """注册项可以带附加信息；登记的是类时，参数从 __init__ 的签名里取。"""
    checks = make_checks()
    assert checks.entry("boxes").meta == {"cost": "light"}
    assert checks.template("boxes") == {"min_size": 2}


def test_select_enables_everything_not_disabled():
    """没写的项照常启用；停用的项连同原因记下来。"""
    config = {"readable": {"enabled": False, "reason": "图片由相机导出"}}
    selection = make_checks().select(config, where="cfg › checks")
    assert selection.chosen == [("boxes", {"min_size": 2})]
    assert selection.skipped == {"readable": "图片由相机导出"}
    assert make_checks().select(None, where="cfg").chosen == [
        ("boxes", {"min_size": 2}),
        ("readable", {}),
    ]


def test_disabling_without_a_reason_is_rejected():
    """停用必须写原因（SRS FR-QC-03 的验收要点）。"""
    with pytest.raises(ConfigError, match="停用必须写原因"):
        make_checks().select({"readable": {"enabled": False}}, where="cfg › checks")


def test_select_points_out_typos():
    """名字、字段写错时提示相近的写法。"""
    with pytest.raises(ConfigError) as info:
        make_checks().select({"boxs": {}}, where="cfg › checks")
    assert "是不是想写 boxes" in info.value.hint
    with pytest.raises(ConfigError) as info:
        make_checks().select({"boxes": {"enable": False}}, where="cfg › checks")
    assert "是不是想写 enabled" in info.value.hint


def test_collect_mode_keeps_going_after_a_failure(caplog):
    """聚合执行：一项出错只记下错误（堆栈进日志），其余照常；流水线执行时错误原样抛出。"""
    checks = make_checks()
    bad = checks.call("boxes", lambda: 1 / 0)
    good = checks.call("readable", lambda: "ok")
    assert not bad.ok and bad.error.startswith("ZeroDivisionError") and good.value == "ok"
    assert "Traceback" in caplog.text
    with pytest.raises(ZeroDivisionError):
        Registry("划分方法").call("hash", lambda: 1 / 0)


def test_import_all_isolates_a_broken_module(tmp_path, monkeypatch):
    """隔离导入：一个模块导入失败，只有它不可用，记进 broken；其余模块照常导入。"""
    pkg = tmp_path / "demo_checks"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "good.py").write_text("LOADED = True\n", encoding="utf-8")
    (pkg / "needs_lib.py").write_text(
        "from demo_checks import table\n"
        "@table.register('partial',description='partial')\n"
        "def partial(): pass\n"
        "import not_installed_library\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    checks = Registry("检查项", mode="collect")
    import importlib

    monkeypatch.setattr(importlib.import_module("demo_checks"), "table", checks, raising=False)
    assert import_all("demo_checks", into=checks) == ["demo_checks.good"]
    assert "partial" not in checks
    assert "not_installed_library" in checks.broken["demo_checks.needs_lib"]


def test_reconcile_lists_every_problem():
    """对账：把配置里的问题全部列出来，而不是遇到第一个就停。"""
    config = {"boxs": {}, "boxes": {"params": {"min_sise": 1}}, "readable": {"enabled": False}}
    problems = make_checks().reconcile(config, where="cfg › checks")
    assert len(problems) == 3
    assert any("boxs" in p for p in problems) and any("min_sise" in p for p in problems)


# ---------------------------------------------------------------- D5：可选依赖
def test_missing_lists_uninstalled_requirements():
    """注册项用 requires 声明可选依赖；missing 只查装没装，不真的导入。"""
    trainers = Registry("训练器")

    @trainers.register(
        "fancy", description="依赖一个没装的库", requires=("not_installed_library", "json")
    )
    class Fancy:
        pass

    @trainers.register("plain", description="不依赖第三方库")
    class Plain:
        pass

    assert trainers.missing("fancy") == ["not_installed_library"]
    assert trainers.missing("plain") == []

"""架构约束：模块之间谁能依赖谁（ADR 0006）。

依赖方向只能是：命令行（odplatform.cli）→ 功能模块（D1 起出现）→ 基础层（odplatform.common）。
反方向的依赖会让基础层没法单独复用、没法单独测试，所以写成测试自动检查。
这类“检查架构规则的测试”叫架构适应度函数（architecture fitness function）。
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def odp_imports(path: Path) -> set[str]:
    """找出一个源文件里导入的所有 odplatform 模块名（只看绝对导入：相对导入已由 ruff 禁止）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):  # 遍历语法树里的每一个节点
        if isinstance(node, ast.Import):  # import odplatform.xxx
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)  # from odplatform.xxx import yyy
    return {name for name in found if name == "odplatform" or name.startswith("odplatform.")}


def module_name(path: Path) -> str:
    """src/odplatform/common/paths.py -> odplatform.common.paths"""
    return ".".join(path.relative_to(SRC).with_suffix("").parts)


def all_modules() -> dict[str, set[str]]:
    """{模块名: 它导入的 odplatform 模块集合}"""
    return {module_name(p): odp_imports(p) for p in (SRC / "odplatform").rglob("*.py")}


def test_common_depends_only_on_itself():
    """基础层只能依赖根包 odplatform（读版本号）和基础层自己。"""
    for module, imports in all_modules().items():
        if not module.startswith("odplatform.common"):
            continue
        bad = {i for i in imports if i != "odplatform" and not i.startswith("odplatform.common")}
        assert not bad, f"{module} 不应依赖 {sorted(bad)}：基础层不许依赖命令行和功能模块"


def test_only_cli_depends_on_cli():
    """命令行是最外层：只有命令行自己（和 __main__）可以导入它。"""
    for module, imports in all_modules().items():
        if module.startswith("odplatform.cli") or module == "odplatform.__main__":
            continue
        bad = {i for i in imports if i.startswith("odplatform.cli")}
        assert not bad, f"{module} 不应依赖命令行 {sorted(bad)}"


def is_feature(module: str) -> bool:
    """是不是功能模块：odplatform 下除命令行、基础层、根包和入口之外的子包，例如 odplatform.reset。"""
    parts = module.split(".")
    return len(parts) >= 2 and parts[1] not in {"cli", "common", "__init__", "__main__"}


def test_features_do_not_depend_on_cli():
    """功能模块在中间层：只能依赖基础层和功能模块，不能依赖命令行。"""
    features = {m: imports for m, imports in all_modules().items() if is_feature(m)}
    assert features, "没有找到任何功能模块：规则可能写错了，这条测试在空转"
    for module, imports in features.items():
        bad = {i for i in imports if i.startswith("odplatform.cli")}
        assert not bad, f"功能模块 {module} 不应依赖命令行 {sorted(bad)}：只有命令行调用功能模块"


def data_part(module: str) -> str | None:
    """模块属于数据模块的哪一部分："core"、某个功能子包的名字（如 "convert"），不在数据模块里时为 None。"""
    parts = module.split(".")
    return parts[2] if len(parts) >= 3 and parts[1] == "data" else None


def test_data_core_depends_on_no_subpackage():
    """data.core 是数据模块的核心：只依赖基础层和自己，不依赖任何功能子包。"""
    for module, imports in all_modules().items():
        if data_part(module) != "core":
            continue
        bad = {i for i in imports if data_part(i) not in (None, "core")}
        assert not bad, f"{module} 不应依赖 {sorted(bad)}：core 不能依赖功能子包"


def test_data_subpackages_depend_only_on_core():
    """数据模块的功能子包只依赖 data.core，彼此不互相依赖。"""
    subpackages = set()
    for module, imports in all_modules().items():
        part = data_part(module)
        # 编排 pipeline 本来就要串起各个子包（D3）
        if part in (None, "core", "__init__", "pipeline"):
            continue
        subpackages.add(part)
        bad = {i for i in imports if data_part(i) not in (None, "core", part)}
        assert not bad, f"{module} 不应依赖 {sorted(bad)}：功能子包只依赖 data.core"
    assert subpackages, "没有找到任何数据功能子包：规则可能写错了，这条测试在空转"


def test_only_cli_depends_on_pipeline():
    """编排 data/pipeline.py 依赖各个功能子包；反过来，只有命令行可以导入它，任何子包都不依赖它。"""
    modules = all_modules()
    assert "odplatform.data.pipeline" in modules, (
        "没有找到 data/pipeline.py：规则可能写错了，这条测试在空转"
    )
    for module, imports in modules.items():
        if module.startswith("odplatform.cli") or module == "odplatform.data.pipeline":
            continue
        assert "odplatform.data.pipeline" not in imports, (
            f"{module} 不应依赖 data.pipeline：只有命令行调用编排"
        )


def test_outside_the_data_module_only_core_is_used():
    """数据模块之外（命令行除外）只能导入 data.core：转换、划分、质检和编排都是数据模块内部的事（D5）。

    训练读取数据集版本，只通过 data.core 公开的版本接口。
    """
    modules = all_modules()
    assert any(m.startswith("odplatform.train") for m in modules), (
        "没有找到训练模块：规则可能写错了，这条测试在空转"
    )
    for module, imports in modules.items():
        if module.startswith(("odplatform.data", "odplatform.cli")):
            continue
        bad = {
            i
            for i in imports
            if i.startswith("odplatform.data.") and not i.startswith("odplatform.data.core")
        }
        assert not bad, f"{module} 不应依赖 {sorted(bad)}：数据模块之外只能用 data.core"


def test_models_do_not_depend_on_training():
    """模型归档只依赖基础层：训练是往里写的一方，列出、查看模型（以及以后的图形界面）是读的一方。"""
    modules = all_modules()
    assert any(m.startswith("odplatform.models") for m in modules), (
        "没有找到 models 模块：这条测试在空转"
    )
    for module, imports in modules.items():
        if module.startswith("odplatform.models"):
            bad = {
                i
                for i in imports
                if i != "odplatform"
                and not i.startswith(("odplatform.common", "odplatform.models"))
            }
            assert not bad, f"{module} 不应依赖 {sorted(bad)}：模型归档只依赖基础层"


def test_evaluation_does_not_depend_on_training():
    """评估只认模型说明和预测器，不碰训练模块：模型从哪里来（哪个训练器、哪个框架），评估不需要知道（D6）。"""
    modules = all_modules()
    assert any(m.startswith("odplatform.eval") for m in modules), "没有找到评估模块：这条测试在空转"
    for module, imports in modules.items():
        if module.startswith("odplatform.eval"):
            bad = {i for i in imports if i.startswith("odplatform.train")}
            assert not bad, f"{module} 不应依赖 {sorted(bad)}：评估只通过模型说明和预测器使用模型"


def test_onnx_backend_needs_no_training_framework():
    """ONNX 后端和它的前后处理不导入 PyTorch 和 Ultralytics（连函数内部的导入也算）：
    导出的意义就是现场的电脑只装 onnxruntime 就能运行（D7）。"""
    for rel in ("odplatform/models/predictors/onnx.py", "odplatform/models/yolo_io.py"):
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        bad = {n for n in names if n.split(".")[0] in ("torch", "ultralytics")}
        assert not bad, f"{rel} 不应导入 {sorted(bad)}"
        assert any(n.startswith("odplatform") for n in names), (
            f"没有读到 {rel} 的导入：这条测试在空转"
        )


def test_inference_uses_only_core_models_and_the_base_layer():
    """推理只依赖基础层、data.core（类别的显示名）和模型归档（预测器）：不碰训练、评估（D8）。"""
    modules = all_modules()
    assert any(m.startswith("odplatform.infer") for m in modules), (
        "没有找到推理模块：这条测试在空转"
    )
    allowed = ("odplatform.common", "odplatform.data.core", "odplatform.models", "odplatform.infer")
    for module, imports in modules.items():
        if module.startswith("odplatform.infer"):
            bad = {i for i in imports if i != "odplatform" and not i.startswith(allowed)}
            assert not bad, f"{module} 不应依赖 {sorted(bad)}"


# ---------------------------------------------------------------- 应用（D9）
APPS = SRC.parents[0] / "apps"


def app_imports(package_dir):
    """一个应用里每个模块导入了什么（包括函数内部的导入）。"""
    found = {}
    for path in package_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {
            n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0
        }
        found[path.relative_to(package_dir).as_posix()] = names
    return found


APP_AND_UI_PACKAGES = ("odp_desktop", "odp_api", "PySide6", "fastapi", "starlette", "uvicorn")


def test_core_does_not_depend_on_any_app():
    """核心库不导入任何应用，也不导入界面库和 Web 框架：核心库没有界面代码，也不知道界面的存在（D9）。

    要看全部导入（包括函数内部的），不能用 all_modules()：它只留下 odplatform 自己的模块，
    拿它查 odp_desktop、PySide6 永远查不到，测试会一直通过。
    """
    imports = app_imports(SRC / "odplatform")
    assert any("PIL" in names for names in imports.values()), (
        "没有读到核心库的第三方导入：这条测试在空转"
    )
    for module, names in imports.items():
        bad = {n for n in names if n.split(".")[0] in APP_AND_UI_PACKAGES}
        assert not bad, f"核心库的 {module} 不应导入 {sorted(bad)}"


def test_rust_desktop_is_an_independent_api_client():
    """Rust 走公开 API，Python 工作区不安装桌面 GUI。"""
    import json
    import tomllib

    root = APPS.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))
    assert "apps/desktop" not in project["tool"]["uv"]["workspace"]["members"]
    desktop = APPS / "desktop"
    manifest = tomllib.loads((desktop / "Cargo.toml").read_text(encoding="utf8"))
    assert "pyo3" not in manifest["dependencies"]
    schema = json.loads((APPS / "web/openapi.json").read_text(encoding="utf8"))
    assert "get" in schema["paths"]["/api/v1/health"]
    assert "/api/v1/health" in (desktop / "src/api.rs").read_text(encoding="utf8")


API_ALLOWED = (  # Web 后端能用的核心库模块（docs/requirements/D9-web.md 第 6 节；表外补充的几项见 ADR 0033）
    "odplatform.common.paths",
    "odplatform.common.errors",
    "odplatform.common.fileio",
    "odplatform.common.logs",
    "odplatform.data.core.config",
    "odplatform.models.catalog",
    "odplatform.models.predictor",
    "odplatform.models.prediction",
    "odplatform.infer.config",
    "odplatform.infer.service",
    "odplatform.infer.frames",
    "odplatform.infer.sources.files",
    # ADR 0040 · 桌面核验服务的窄接口。不能直接调用任何模型插件。
    "odplatform.common.fingerprint",
    "odplatform.football.analysis",
    "odplatform.football.exposure",
    "odplatform.football.export",
    "odplatform.football.media",
    "odplatform.football.model_sources",
    "odplatform.football.playback",
    "odplatform.football.registry",
)
INFERENCE_LIBRARIES = ("ultralytics", "onnxruntime", "tensorrt", "torch", "cv2")


def test_api_uses_only_the_listed_core_modules():
    """Web 后端只用列出的核心库模块：不碰命令行、不直接用预测器的实现、不导入推理框架（FR-W15）。"""
    imports = app_imports(APPS / "api" / "src" / "odp_api")
    assert imports, "没有找到 Web 后端的代码：这条测试在空转"
    for module, names in imports.items():
        core = {n for n in names if n.split(".")[0] == "odplatform"}
        bad = {n for n in core if n not in API_ALLOWED}
        assert not bad, f"Web 后端的 {module} 不应导入 {sorted(bad)}"
        others = {n for n in names if n.split(".")[0] in ("odp_desktop", "PySide6")}
        assert not others, f"Web 后端的 {module} 不应导入别的应用和界面库 {sorted(others)}"
        engines = {n for n in names if n.split(".")[0] in INFERENCE_LIBRARIES}
        assert not engines, (
            f"Web 后端的 {module} 不应导入推理框架 {sorted(engines)}：推理在核心库里"
        )


def test_football_api_calls_domain_services_only():
    """专门防止领域接口的例外被通用 Web 接口或插件实现滥用。"""
    for module, names in app_imports(APPS / "api" / "src" / "odp_api").items():
        for name in names:
            if name.startswith("odplatform.football"):
                assert module.startswith("football_"), (module, name)
                assert ".plugins" not in name and name not in (
                    "odplatform.football",
                    "odplatform.football.inference",
                )
            if module.startswith("football_"):
                assert not name.startswith(
                    ("odplatform.eval", "odplatform.train", "odplatform.models", "odplatform.cli")
                ), (module, name)

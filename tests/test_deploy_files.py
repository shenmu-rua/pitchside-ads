"""部署文件的一致性（D10，ADR 0034）：不需要 Docker，读文件逐条核对 D10-deploy.md 第 5 节里能静态检查的要求。

每条测试先确认找到了要检查的那一段再下结论：文件改了名、换了写法时测试失败，而不是悄悄空转。
"""

import fnmatch
import json
import re
import tomllib
from pathlib import Path

import yaml

from pitchside_ads.common.draw import FONT_CANDIDATES
from pitchside_ads.common.run import ENV_CODE_COMMIT, ENV_CODE_LOCK

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "deploy" / "Dockerfile"
DOCKERIGNORE = ROOT / ".dockerignore"
COMPOSE = ROOT / "compose.yaml"
ENV_EXAMPLE = ROOT / "deploy" / "env.example"
COMPOSE_GPU = ROOT / "deploy" / "compose.gpu.yaml"
RUNTIME_STAGES = ("web", "cli")  # 交给使用者运行的镜像：写入代码版本
# 以非 root 账号运行的阶段（测试也是：有的测试 root 测不出效果）
NON_ROOT_STAGES = (*RUNTIME_STAGES, "test")


# ---------------------------------------------------------------- 读 Dockerfile
def instructions() -> list[str]:
    """Dockerfile 的指令：续行（行尾 \\）拼成一条，去掉注释和空行。"""
    result, current = [], ""
    for raw in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        result.append((current + line).strip())
        current = ""
    assert result, "Dockerfile 里没有任何指令：测试在空转"
    return result


def global_args() -> dict[str, str]:
    """第一个 FROM 之前的 ARG 及其默认值（只能用在 FROM 里）。"""
    found = {}
    for item in instructions():
        if item.startswith("FROM "):
            break
        if item.startswith("ARG ") and "=" in item:
            key, value = item[4:].split("=", 1)
            found[key.strip()] = value.strip().strip('"')
    return found


def stages() -> dict[str, list[str]]:
    """阶段名 → 这个阶段的指令（含 FROM 本身），按出现顺序。"""
    result: dict[str, list[str]] = {}
    name = None
    for item in instructions():
        if item.startswith("FROM "):
            match = re.fullmatch(r"FROM (\S+) AS (\S+)", item)
            assert match, f"每个阶段都要起名字（FROM 镜像 AS 名字）：{item}"
            name = match.group(2)
            result[name] = []
        if name is not None:
            result[name].append(item)
    return result


def stage(name: str) -> list[str]:
    found = stages()
    assert name in found, f"Dockerfile 里没有阶段 {name}：测试在空转"
    return found[name]


def env_of(lines: list[str]) -> dict[str, str]:
    """一组指令里 ENV 设置的变量（只支持本项目用的 KEY=VALUE 写法）。"""
    result = {}
    for item in lines:
        if item.startswith("ENV "):
            for pair in item[4:].split():
                key, _, value = pair.partition("=")
                result[key] = value
    return result


def image_of(item: str) -> str:
    """FROM 指令里的镜像，替换掉全局 ARG。"""
    image = item.split()[1]
    for key, value in global_args().items():
        image = image.replace(f"${{{key}}}", value)
    return image


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


# ---------------------------------------------------------------- 版本固定（FR-DP2）
def test_base_images_are_pinned():
    """基础镜像都写明版本，不用 latest：今天和半年后构建出来的是同一套环境。"""
    names = set(stages())
    external = [image_of(i) for i in instructions() if i.startswith("FROM ")]
    external = [image for image in external if image not in names]
    assert len(external) >= 3, f"只找到 {external}：测试在空转"
    for image in external:
        _, _, tag = image.rpartition(":")
        assert tag and "/" not in tag, f"{image} 没有写版本"
        assert tag != "latest" and re.search(r"\d", tag), f"{image} 的版本不固定"


def test_python_version_matches_python_version_file():
    """镜像里的 Python 小版本与 .python-version 一致（锁文件按它解析）。"""
    wanted = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    image = global_args()["PYTHON_IMAGE"]
    assert image.split(":")[1].startswith(f"{wanted}-"), (
        f"{image} 与 .python-version（{wanted}）不一致"
    )


def test_uv_version_matches_build_backend():
    """镜像里的 uv 在 pyproject.toml 构建后端要求的范围内（uv_build 与 uv 同版本发布）。"""
    with (ROOT / "pyproject.toml").open("rb") as f:
        requires = tomllib.load(f)["build-system"]["requires"]
    spec = next(r for r in requires if r.startswith("uv_build"))
    low = re.search(r">=([\d.]+)", spec).group(1)
    high = re.search(r"<([\d.]+)", spec).group(1)
    uv = global_args()["UV_VERSION"]
    assert version_tuple(low) <= version_tuple(uv) < version_tuple(high), (
        f"镜像里的 uv {uv} 不在 {spec} 的范围内"
    )


def test_node_version_matches_ci_and_engines():
    """构建前端的 Node 与持续集成同一个大版本，并满足 package.json 的 engines。"""
    image = global_args()["NODE_IMAGE"]
    major = int(re.match(r"(\d+)", image.split(":")[1]).group(1))
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"node-version: {major}" in ci, f"{image} 与持续集成里的 Node 版本不一致"
    engines = json.loads((ROOT / "apps" / "web" / "package.json").read_text(encoding="utf-8"))
    minimum = int(re.search(r"(\d+)", engines["engines"]["node"]).group(1))
    assert major >= minimum


def test_dependencies_come_only_from_lock_files():
    """Python 依赖一律 uv sync --locked，前端一律 npm ci；不出现 pip install、npm install（AGENTS.md 第 2 节）。"""
    runs = [i for i in instructions() if i.startswith("RUN ")]
    syncs = [r for r in runs if "uv sync" in r]
    assert len(syncs) >= 2, "Dockerfile 里没有找到 uv sync：测试在空转"
    for run in syncs:
        assert "--locked" in run, f"没有按锁文件安装：{run}"
    text = " ".join(runs)
    assert "pip install" not in text
    assert "npm ci" in text and "npm install" not in text


# ---------------------------------------------------------------- Web 镜像（FR-DP3、DP4）
def test_web_image_installs_only_the_web_backend():
    """Web 镜像只装 pitchside-api 及其依赖：不装 PySide6。"""
    syncs = [i for i in stage("api-build") if "uv sync" in i]
    assert syncs, "api-build 阶段没有 uv sync：测试在空转"
    for run in syncs:
        assert "--package pitchside-api" in run and "--all-packages" not in run, run
        assert "--no-dev" in run, f"运行镜像不装开发依赖：{run}"


def test_cli_image_installs_only_the_core_library():
    """命令行镜像只装核心库（不带 --package、不带 --all-packages），入口是 pitchside，带 OpenCV 要的系统库。"""
    syncs = [i for i in stage("cli-build") if "uv sync" in i]
    assert syncs, "cli-build 阶段没有 uv sync：测试在空转"
    for run in syncs:
        assert "--package" not in run and "--all-packages" not in run, run
        assert "--no-dev" in run, f"运行镜像不装开发依赖：{run}"
    lines = stage("cli")
    assert [i for i in lines if i.startswith("ENTRYPOINT ")] == ['ENTRYPOINT ["pitchside"]']
    assert "libgl1" in " ".join(i for i in lines if i.startswith("RUN "))


def test_runtime_images_carry_the_code_version():
    """运行镜像写入构建时的提交号与锁文件路径（FR-DP9），变量名与核心库 common.run 读的一致。"""
    for name in RUNTIME_STAGES:
        lines = stage(name)
        env = env_of(lines)
        assert env.get(ENV_CODE_COMMIT) == "${PITCHSIDE_CODE_COMMIT}", f"阶段 {name} 没有写入提交号"
        lock = env.get(ENV_CODE_LOCK)
        assert lock, f"阶段 {name} 没有写入锁文件路径"
        copies = [i for i in lines if i.startswith("COPY ") and i.endswith(f" {lock}")]
        assert copies and "uv.lock" in copies[0], f"阶段 {name} 没有把 uv.lock 拷到 {lock}"


def test_test_target_runs_the_same_checks_as_ci():
    """test 目标与持续集成的 apps 任务是同一组检查：装全部应用，格式、代码检查、测试。"""
    lines = stage("test")
    text = " ".join(lines)
    assert "uv sync --locked --all-packages" in text
    for check in ("ruff format --check", "ruff check", "pytest"):
        assert check in text, f"test 目标少了 {check}"
    assert "cargo build" not in text
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = " ".join(step.get("run", "") for step in ci["jobs"]["apps"]["steps"])
    for check in ("uv sync --locked --all-packages", "ruff format --check", "ruff check", "pytest"):
        assert check in steps, f"持续集成的 apps 任务少了 {check}：两边要一致"


def test_ci_builds_and_smoke_tests_the_images():
    """持续集成的 docker 任务：跑 test 目标、构建镜像、启动、冒烟测试、备份与恢复（FR-DP12）。"""
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "docker" in ci["jobs"], "持续集成没有 docker 任务"
    steps = " ".join(step.get("run", "") for step in ci["jobs"]["docker"]["steps"])
    parts = (
        "--target test",
        "compose",
        "deploy/smoke.py",
        "pitchside-api backup",
        "pitchside-api restore",
    )
    for part in parts:
        assert part in steps, f"docker 任务少了 {part}"


def test_web_is_the_default_target():
    """不写 --target 时构建的是 Web 镜像：默认目标是 Dockerfile 的最后一个阶段。"""
    assert list(stages())[-1] == "web"


def test_runtime_images_do_not_run_as_root():
    """交给使用者运行的镜像与测试都以非 root 账号运行（NFR-DP4）。"""
    for name in NON_ROOT_STAGES:
        users = [i.split()[1] for i in stage(name) if i.startswith("USER ")]
        assert users, f"阶段 {name} 没有 USER：会以 root 运行"
        assert users[-1] not in ("root", "0", "0:0"), f"阶段 {name} 以 root 运行"


def test_timezone_and_chinese_font_are_fixed():
    """时区与中文字体在 base 阶段固定：统计按本地日期汇总，中文标签要有字体，结果才与宿主机一致。"""
    lines = stage("base")
    installs = " ".join(i for i in lines if i.startswith("RUN "))
    assert "tzdata" in installs, "base 阶段没装 tzdata：TZ 不起作用，时间都是 UTC"
    assert "fonts-noto-cjk" in installs, "base 阶段没装中文字体"
    env = env_of(lines)
    assert env.get("TZ"), "base 阶段没有设置 TZ"
    assert env.get("PITCHSIDE_FONT") in FONT_CANDIDATES, (
        "PITCHSIDE_FONT 应当是 common.draw.FONT_CANDIDATES 里的路径：环境变量丢了也找得到同一个字体"
    )
    assert env.get("PITCHSIDE_HOME") == "/workspace", "工作区由挂载提供：PITCHSIDE_HOME=/workspace"


def test_web_runs_one_process_and_has_a_healthcheck():
    """Web 端只开一个进程、监听所有网卡（对外开放由端口映射决定）、健康检查访问 /api/v1/health。"""
    lines = stage("web")
    cmds = [i for i in lines if i.startswith("CMD ")]
    assert cmds, "web 阶段没有 CMD：测试在空转"
    cmd = json.loads(cmds[-1][4:])
    assert cmd[0] == "pitchside-api"
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0"
    assert "--web" in cmd, "前端页面由后端一并提供"
    assert "--workers" not in " ".join(instructions()), "检测器与批量任务只能在一个进程里"
    app = (ROOT / "apps" / "api" / "src" / "pitchside_api" / "app.py").read_text(encoding="utf-8")
    prefix = re.search(r'API_PREFIX = "([^"]+)"', app).group(1)
    checks = [i for i in lines if i.startswith("HEALTHCHECK ")]
    assert checks and f"{prefix}/health" in checks[-1], "健康检查要访问后端的 /health 接口"


# ---------------------------------------------------------------- .dockerignore（FR-DP5）
def dockerignore() -> set[str]:
    lines = DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
    patterns = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    assert patterns, ".dockerignore 是空的：测试在空转"
    return patterns


def as_docker_pattern(pattern: str, base: str = "") -> str:
    """把一行 .gitignore 换成 .dockerignore 的写法：去掉末尾的 /；以 / 开头或中间有 / 的相对所在目录，其余匹配任意层级。"""
    pattern = pattern.rstrip("/")
    if pattern.startswith("/") or "/" in pattern:
        return f"{base}{pattern.lstrip('/')}"
    return f"{base}**/{pattern}"


def test_dockerignore_covers_gitignore():
    """不进 git 的东西也不进镜像：.gitignore（含 apps/web/.gitignore）的每一行在 .dockerignore 里都有对应的一行。"""
    patterns = dockerignore()
    sources = [(ROOT / ".gitignore", ""), (ROOT / "apps" / "web" / ".gitignore", "apps/web/")]
    checked = 0
    for path, base in sources:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "!")):
                continue
            expected = as_docker_pattern(line, base)
            assert expected in patterns, (
                f"{path.name} 里的 {line} 在 .dockerignore 里应写成 {expected}"
            )
            checked += 1
    assert checked >= 10, "从 .gitignore 里读到的条目太少：测试在空转"
    assert {".git", ".env"} <= patterns


def test_dockerignore_keeps_what_the_build_needs():
    """构建要拷进镜像的文件不能被 .dockerignore 排除（例如把 src/ 或 uv.lock 排除了，构建会失败或装出别的东西）。"""
    patterns = dockerignore()
    sources = []
    for item in instructions():
        if item.startswith("COPY ") and "--from=" not in item:
            sources += item.split()[1:-1]
    assert "uv.lock" in sources and "src/" in sources, "没有找到拷代码的 COPY：测试在空转"
    for source in sources:
        path = source.rstrip("/")
        prefixes = ["/".join(path.split("/")[: n + 1]) for n in range(len(path.split("/")))]
        for pattern in patterns:
            bare = pattern.removeprefix("**/")
            for prefix in prefixes:
                hit = fnmatch.fnmatch(prefix, pattern) or (
                    pattern.startswith("**/") and fnmatch.fnmatch(prefix.split("/")[-1], bare)
                )
                assert not hit, f".dockerignore 的 {pattern} 排除了构建要用的 {source}"


# ---------------------------------------------------------------- 编排（FR-DP6）
def compose() -> dict:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert data and data.get("services"), "compose.yaml 里没有服务：测试在空转"
    return data


def env_example() -> dict[str, str]:
    """deploy/env.example 里的变量（去掉引号）。"""
    result = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            key, _, value = line.partition("=")
            result[key.strip()] = value.strip().strip('"')
    assert result, "env.example 里没有变量：测试在空转"
    return result


def project_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def test_web_service_builds_the_web_target():
    """Web 服务用 deploy/Dockerfile 的 web 目标构建，镜像标签就是版本号。"""
    web = compose()["services"]["web"]
    assert web["build"]["dockerfile"] == "deploy/Dockerfile"
    assert web["build"]["target"] == "web"
    assert web["image"].startswith("pitchside-web:${PITCHSIDE_VERSION")
    assert "command" not in web and "entrypoint" not in web, "启动命令只在 Dockerfile 里写一处"


def test_workspace_must_be_given_explicitly():
    """工作区目录不设默认值：.env 里没写就报错（ADR 0005 的同一个道理），并挂到 /workspace。"""
    for name, service in compose()["services"].items():
        mounts = [v for v in service.get("volumes", []) if v.endswith(":/workspace")]
        assert mounts, f"服务 {name} 没有挂载工作区"
        assert mounts[0].startswith("${PITCHSIDE_WORKSPACE:?"), (
            f"服务 {name} 的工作区目录不能有默认值"
        )


def test_port_is_bound_to_localhost_by_default():
    """端口默认只绑宿主机 127.0.0.1：Web 端没有登录（NG-03），对内网开放要部署者明确改。"""
    ports = compose()["services"]["web"]["ports"]
    assert ports, "Web 服务没有端口映射：测试在空转"
    for port in ports:
        assert port.startswith("${PITCHSIDE_BIND:-127.0.0.1}:"), f"端口映射 {port} 默认不应对外开放"


def test_web_service_restarts_and_forwards_signals():
    """异常退出自动重启；init 转发停止信号，批量任务线程能正常收尾（NFR-DP5）；日志有上限。"""
    web = compose()["services"]["web"]
    assert web["restart"] == "unless-stopped"
    assert web["init"] is True
    assert web["logging"]["options"]["max-size"]


def test_env_example_documents_every_variable():
    """compose.yaml 用到的每个变量都在 deploy/env.example 里有说明；示例里的版本号与 pyproject.toml 一致。"""
    used = set(re.findall(r"\$\{([A-Z_]+)", COMPOSE.read_text(encoding="utf-8")))
    assert "PITCHSIDE_WORKSPACE" in used, "compose.yaml 里没有找到变量：测试在空转"
    documented = env_example()
    assert used <= set(documented), f"env.example 缺少 {sorted(used - set(documented))}"
    assert documented["PITCHSIDE_VERSION"] == project_version(), (
        "env.example 的 PITCHSIDE_VERSION 与 pyproject.toml 的版本号不一致"
    )


def test_example_workspace_is_outside_the_repository():
    """示例里的工作区与备份目录都在代码仓库之外：数据不会被误提交，也不会被打进构建上下文。"""
    documented = env_example()
    for key in ("PITCHSIDE_WORKSPACE", "PITCHSIDE_BACKUP_DIR"):
        path = (ROOT / documented[key]).resolve()
        assert ROOT.resolve() not in (path, *path.parents), f"{key} 的示例路径在仓库里面"


def test_cli_service_is_only_for_run():
    """命令行服务只在 docker compose run 时用（profile），共用工作区；训练的数据加载要足够的共享内存。"""
    cli = compose()["services"]["cli"]
    assert cli["build"]["target"] == "cli"
    assert cli["profiles"] == ["cli"], "docker compose up 不应启动命令行服务"
    assert cli["shm_size"], "Docker 默认只给 64 MB 共享内存，多进程加载数据会崩溃"


def test_gpu_overlay_installs_training_and_requests_gpus():
    """GPU 叠加文件：命令行镜像装训练框架，申请 NVIDIA GPU，镜像标签与普通命令行镜像分开。"""
    gpu = yaml.safe_load(COMPOSE_GPU.read_text(encoding="utf-8"))["services"]["cli"]
    extras = gpu["build"]["args"]["PITCHSIDE_CLI_EXTRAS"].split()
    with (ROOT / "pyproject.toml").open("rb") as f:
        declared = tomllib.load(f)["project"]["optional-dependencies"]
    assert "train" in extras and set(extras) <= set(declared), extras
    devices = gpu["deploy"]["resources"]["reservations"]["devices"]
    assert devices[0]["driver"] == "nvidia" and "gpu" in devices[0]["capabilities"]
    assert gpu["image"] != compose()["services"]["cli"]["image"]

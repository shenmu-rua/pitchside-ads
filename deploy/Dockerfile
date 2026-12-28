# syntax=docker/dockerfile:1
# =====================================================================
# Pitchside Ads 镜像（D10，ADR 0034）：一份文件，几个目标，运行环境只有 base 阶段一个来源。
#
#   docker build -f deploy/Dockerfile --target web -t pitchside-web:<版本> .    Web 端：pitchside-api 加前端页面（默认目标）
#   docker build -f deploy/Dockerfile --target cli -t pitchside-cli:<版本> .    命令行 pitchside：数据、训练、评估、推理
#   docker build -f deploy/Dockerfile --target test .                         在容器里以非 root 跑三道检查
#
# 构建上下文是仓库根目录（命令最后的那个点）。镜像里只有代码和依赖，没有工作区：
# 工作区挂到 /workspace（PITCHSIDE_HOME）。依赖只从锁文件来：Python 用 uv sync --locked，前端用 npm ci。
# 平常用 compose.yaml 构建和启动，不必手敲上面的命令；可改的参数见 deploy/env.example。
# =====================================================================

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG NODE_IMAGE=node:22-bookworm-slim
ARG UV_VERSION=0.11.32

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------- 前端：只把构建结果 dist/ 交给 Web 镜像
FROM ${NODE_IMAGE} AS web-build
ARG NPM_REGISTRY
WORKDIR /web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm \
    npm ci ${NPM_REGISTRY:+--registry=$NPM_REGISTRY}
COPY apps/web/ ./
RUN npm run build

# ---------------------------------------------------------------- 运行环境：各目标共用
# 时区与中文字体决定了结果是否和宿主机一致：统计按本地日期汇总（ADR 0033），中文标签要有字体（common.draw）。
FROM ${PYTHON_IMAGE} AS base
ARG APT_MIRROR
ARG PITCHSIDE_UID=1000
ARG PITCHSIDE_GID=1000
ARG DEBIAN_FRONTEND=noninteractive
RUN set -eux; \
    if [ -n "${APT_MIRROR:-}" ]; then \
        sed -i "s|http://deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi; \
    apt-get update; \
    apt-get install -y --no-install-recommends tzdata fonts-noto-cjk; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd --gid "${PITCHSIDE_GID}" pitchside; \
    useradd --uid "${PITCHSIDE_UID}" --gid "${PITCHSIDE_GID}" --create-home --shell /usr/sbin/nologin pitchside; \
    mkdir -p /workspace /opt/pitchside; \
    chown pitchside:pitchside /workspace
# TZ：可以在 .env 里改；PITCHSIDE_FONT：这个路径同时也在 common.draw.FONT_CANDIDATES 里，环境变量丢了也找得到。
# XDG_*、YOLO_CONFIG_DIR、MPLCONFIGDIR：第三方库自己的缓存与设置放 /tmp，任意 UID 都能写，也不进工作区。
ENV TZ=Asia/Shanghai \
    LANG=C.UTF-8 \
    PITCHSIDE_HOME=/workspace \
    PITCHSIDE_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    XDG_CACHE_HOME=/tmp/pitchside-cache \
    XDG_CONFIG_HOME=/tmp/pitchside-config \
    YOLO_CONFIG_DIR=/tmp/pitchside-config/Ultralytics \
    MPLCONFIGDIR=/tmp/pitchside-config/matplotlib \
    PATH=/opt/venv/bin:${PATH}

# ---------------------------------------------------------------- Python 依赖的构建环境
# 先只拷依赖声明：只改代码时，下面“装依赖”那一层直接用缓存，不重新下载（NFR-DP3）。
# 国内构建慢：不要换 UV_DEFAULT_INDEX（锁文件记的是 pypi.org，换源后 --locked 会判定锁文件过期），用构建代理 HTTP_PROXY、HTTPS_PROXY。
FROM base AS py-build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
COPY apps/api/pyproject.toml apps/api/README.md apps/api/

# ---------------------------------------------------------------- Web 后端：只装 pitchside-api（不装 PySide6、不装训练框架）
FROM py-build AS api-build
ARG PITCHSIDE_API_EXTRAS="onnx"
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace --package pitchside-api \
        $(for e in ${PITCHSIDE_API_EXTRAS}; do printf ' --extra %s' "$e"; done)
COPY src/ src/
COPY apps/api/src/ apps/api/src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package pitchside-api \
        $(for e in ${PITCHSIDE_API_EXTRAS}; do printf ' --extra %s' "$e"; done)

# ---------------------------------------------------------------- 命令行：只装核心库（uv sync 不带 --package 就是只装根项目）
# 可选依赖组由构建参数决定：默认 onnx infer；GPU 训练用 train export onnx infer（PyPI 上 Linux 版 PyTorch 自带 CUDA 运行库）
FROM py-build AS cli-build
ARG PITCHSIDE_CLI_EXTRAS="onnx infer"
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace \
        $(for e in ${PITCHSIDE_CLI_EXTRAS}; do printf ' --extra %s' "$e"; done)
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable \
        $(for e in ${PITCHSIDE_CLI_EXTRAS}; do printf ' --extra %s' "$e"; done)

# ---------------------------------------------------------------- 测试：与运行镜像同一个 base，以非 root 账号跑三道检查（FR-DP10）
# 命令与持续集成的 apps 任务相同；构建成功就是全部通过。需要非 root 才能测出效果的那项测试在这里会真正运行。
# /src 归 root 所有、对 pitchside 只读：检查都关掉缓存，测试只往临时目录写。
FROM py-build AS test
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        libgl1 libfontconfig1 libglib2.0-0; \
    rm -rf /var/lib/apt/lists/*
COPY . /src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --all-packages
USER pitchside
RUN ruff format --check --no-cache \
    && ruff check --no-cache \
    && pytest -q -p no:cacheprovider

# ---------------------------------------------------------------- 命令行镜像
# docker compose run --rm cli <子命令>：与 Web 端共用同一个工作区。OpenCV（infer 组）的 PyPI 版需要 libGL 与 GLib。
FROM base AS cli
ARG PITCHSIDE_VERSION=dev
ARG PITCHSIDE_CODE_COMMIT=
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0; \
    rm -rf /var/lib/apt/lists/*
COPY --from=cli-build /opt/venv /opt/venv
COPY --from=cli-build /src/uv.lock /opt/pitchside/uv.lock
ENV PITCHSIDE_CODE_COMMIT=${PITCHSIDE_CODE_COMMIT} \
    PITCHSIDE_CODE_LOCK=/opt/pitchside/uv.lock
LABEL org.opencontainers.image.title="Pitchside Ads CLI" \
      org.opencontainers.image.description="Pitchside Ads 命令行工具" \
      org.opencontainers.image.version="${PITCHSIDE_VERSION}" \
      org.opencontainers.image.revision="${PITCHSIDE_CODE_COMMIT}"
USER pitchside
WORKDIR /workspace
ENTRYPOINT ["pitchside"]
CMD ["--help"]

# ---------------------------------------------------------------- Web 端（默认目标，放在最后）
FROM base AS web
ARG PITCHSIDE_VERSION=dev
ARG PITCHSIDE_CODE_COMMIT=
COPY --from=api-build /opt/venv /opt/venv
COPY --from=api-build /src/uv.lock /opt/pitchside/uv.lock
COPY --from=web-build /web/dist /opt/pitchside/web
ENV PITCHSIDE_CODE_COMMIT=${PITCHSIDE_CODE_COMMIT} \
    PITCHSIDE_CODE_LOCK=/opt/pitchside/uv.lock
LABEL org.opencontainers.image.title="Pitchside Ads Web" \
      org.opencontainers.image.description="Pitchside Ads Web 应用与分析服务" \
      org.opencontainers.image.version="${PITCHSIDE_VERSION}" \
      org.opencontainers.image.revision="${PITCHSIDE_CODE_COMMIT}"
USER pitchside
WORKDIR /workspace
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"]
# 只开一个进程：检测器、批量任务线程、SQLite 都在这个进程里（ADR 0033、0034），不要加 --workers。
# 容器里监听 0.0.0.0，对外开不开放由 compose.yaml 的端口映射决定（默认只绑宿主机 127.0.0.1，NG-03）。
CMD ["pitchside-api", "--host", "0.0.0.0", "--port", "8000", "--web", "/opt/pitchside/web"]

# 0032 采用 Monorepo：核心库留在根目录，应用放 apps/，用 uv 工作区连接

- 状态：已采纳
- 关联阶段：D9（桌面端里程碑 M2）

## 背景
项目里出现了第二个可以独立运行的东西：核心库加命令行之外，还有桌面端，之后还有 Web 后端和前端。放在一个仓库里，还是拆成多个仓库？
桌面端依赖的 PySide6 有上百 MB，部署 Web 服务器时不应该装它；核心库的改动（比如本阶段流水线新增的停止信号）要和用到它的应用一起提交、一起测试。

## 决定
- 一个仓库（Monorepo）。核心库留在根目录不动（`src/pitchside_ads/`），应用放进 `apps/`：`apps/desktop`（之后是 `apps/api`、`apps/web`）。
- Python 部分用 uv 的工作区连接：根目录 `pyproject.toml` 的 `[tool.uv.workspace]` 列出成员，共用一份 `uv.lock`；
  应用通过 `[tool.uv.sources] pitchside-ads = { workspace = true }` 依赖核心库。前端是 Node 项目，有自己的锁文件。
- 每个应用的依赖只写在它自己的 `pyproject.toml` 里：`uv sync` 只装核心库；`uv sync --package pitchside-desktop` 只装桌面端需要的；
  `uv sync --all-packages` 全部安装。
- 应用的测试放在 `apps/<应用>/tests/`，根目录的 `uv run pytest` 一起运行；没装这个应用时，它的测试自动跳过。

## 备选方案
- 多个仓库：核心库改一个接口，要先发版本、再到每个应用的仓库里升级，中间几天各仓库对不上；一次跨仓库的改动没法原子提交。
- 把核心库也挪进 `apps/` 或 `packages/` 下（根目录只做容器）：所有可交付物地位对称，但 D0 到 D8 的路径要全部搬家。
  核心库只有一个时，留在根目录更简单。

## 后果
- 持续集成要分别检查“只装核心库”和“装全部应用”两种环境。
- 应用之间不许互相导入，由架构测试检查；共用的东西放进核心库。

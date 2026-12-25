# odp-desktop：桌面端

现场安全员用的桌面软件：选相机（或视频、网络流、图片文件夹）、选模型、点开始，画面里出现中文标签；有人没戴安全帽时明显地提醒。
需求见 `docs/requirements/D9-desktop.md`。

```bash
uv sync --all-packages          # 在仓库根目录执行：核心库 + 桌面端
uv run odp-desktop              # 启动；也可以 uv run python -m odp_desktop
```

读视频、相机、网络流需要 OpenCV（`uv sync --all-packages --extra infer`）；用 ONNX 后端需要 onnxruntime（`--extra onnx`）。

## 和核心库的关系

桌面端不包含任何检测逻辑：读帧、预测、阈值、绘制、流水线全部调用核心库（`odplatform.infer`），所以同一张图和 `odp infer run` 的结果完全一致。
桌面端只做三件事：收集界面上的选择、拼成推理配置交给核心库；把核心库画好的帧显示出来；根据检测结果告警。

## 目录

```
src/odp_desktop/
  app.py            启动：日志 → 主题 → 找工作区 → 主窗口
  main_window.py    主窗口：设置栏、画面、状态、告警记录、日志、状态栏
  session.py        一次检测：拼推理配置、后台线程、桌面端输出 desktop、重连提示
  alarms.py         告警：连续 N 帧、冷却时间（纯逻辑，单独测试）
  catalog.py        模型列表（只读模型说明）与后端
  sources.py        输入源 → 推理配置的 source 段；找相机
  settings.py       设置：工作区的 var/desktop/settings.json
  workspace.py      找工作区，找不到时让使用者选一次并记住
  workers.py        后台任务（找相机等）
  theme.py          配色、字体、小图标；类别颜色取自核心库的绘制模块
  style.qss         样式表（颜色写成 @token，由 theme.py 替换）
  widgets/          标题栏、面板、画面显示、日志面板、设置栏
tests/              QT_QPA_PLATFORM=offscreen 下运行；没装桌面端时自动跳过
```

## 三条硬性约束

1. 流水线在后台线程里运行；任何控件只在界面线程里操作（后台线程只发 Qt 信号）。
2. 不在界面里写检测逻辑：不调用预测器、不自己过滤阈值、不自己画框。
3. 不写阈值：阈值来自模型说明；模型说明里没有就不让开始。

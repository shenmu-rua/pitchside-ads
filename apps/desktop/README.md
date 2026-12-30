# 足球场边广告栏 · Rust 桌面端

独立 Cargo 工程，采用 egui / eframe。工作台通过本机 API 导入素材、查看曝光、复核证据与交付报告。只运行桌面程序也能看到离线状态。

服务启用[三模型补检](../../docs/football-vote-review.md)后，可在「证据复核」切换补检帧，在「核算修订」用「仅补检」筛选。图库近邻供参考，复核前不计品牌时长。

启用[录像内图形提示](../../docs/football-graphic.md)后，时间轴紫色标记表示图形相似候选。在「证据复核」切换图形帧，点击「核对」跳转到文字参考，再点「返回图形帧」回到原位置。在「核算修订」可用「仅图形提示」筛选，也可输入提示品牌编号。筛选基于原始记录，已修订的候选仍可追溯。

服务启用[提示过滤与比分条排除](../../docs/football-rejection-run.md)后，近邻被隐藏时可查看相似度不足、分差过小或颜色冲突的原因。比分条候选不进入品牌复核和计时。

## 播出总览

「曝光与复核定位」按当前修订的品牌有效时长展示前五名。点击时间码可跳转至该品牌首个有效区间、首个待识别区间或断档后恢复采样的位置。没有对应采样时不跳转。不同品牌的时长可能重叠。趋势图展示栏面占画面比例，品牌计时以服务端报告为准。

## 配置分析模型

从仓库根目录运行 `./scripts/report-api.ps1`，再打开桌面程序。以本机管理员身份进入「工具 → 报告模型设置」，无需先导入比赛。也可从「连接与授权」或已完成录像的「分析报告」进入。

使用本机 CUDA 训练环境时，改用 `./scripts/report-api.ps1 -Cuda` 启动，然后在素材导入时选择 GPU。可先加 `-Check` 只检查环境。

1. 填写完整 HTTPS 接口地址（通常以 `/v1/chat/completions` 结尾）、模型名称及 API 密钥。不要把模型密钥填入本机访问密钥栏。
2. 「测试连接」只发送固定短消息，可能产生一次调用费用。测试不保存修改。「保存配置」在本机加密写入，不请求模型。两者可独立使用。
3. 关闭再打开可核对地址、模型及密钥状态。原地址下密钥留空即沿用，改地址需要重新输入。清除已保存配置时需要再次确认。如后端启用了环境变量配置，将回退到该配置。

## 分析报告

用管理员身份打开已完成的录像或直播任务，进入「分析报告 → 预览本机摘要」。核对版本、五个数字、目标域名和模型后，如需模型解读，点击「同意本次发送并生成分析」。外部服务默认关闭，[服务端配置与隐私说明](../../docs/football-services.md#模型分析草稿)列出接入方法。不要把模型密钥填入桌面的本机访问密钥栏。

可以复制全文，Windows 还可另存为新的 TXT 文件。刷新、切换任务或重新连接前请保存所需草稿。正式证据和签认仍从「报告交付」操作。单张图片不提供时长分析。

## 开发

### 真实录像联调

在上传命令的设备号后可追加图库编号，例如 `0 gallery:sponsors`。图库未校准时，桌面端显示近邻候选供复核，未复核不自动计费。参见[品牌联调和估值](../../docs/football-brand-run.md)。

在隔离的本机测试工作区启动 API，准备空的本机输出目录。在本目录使用项目 Rust 工具链执行以下命令。示例只连接回环地址，不带本机令牌，适用于未启用鉴权的隔离服务。端口、文件、模型编号与设备按实际目录替换。

```powershell
cargo run --locked --example check_recording -- 18671 C:\reports upload C:\clips\game.webm 比赛复核 bundle:board-main bundle:logo-main 0
cargo run --locked --example check_recording -- 18671 C:\reports inspect $job
```

首条命令创建任务，使用桌面客户端默认的每秒 2 帧采样。标志编号换为 `-` 可只运行栏面模型。第二条命令只检查已有任务，`$job` 填首条返回的任务编号。两条命令均读取报告、签认版本、时间轴、原帧、叠图及掩膜，核对 ZIP 摘要后保存，不覆盖同名文件。实测记录见[正式测试与录像联调](../../docs/football-acceptance-run.md)。

本机已在项目忽略目录安装 Rust GNU 和 MinGW 工具。脚本优先使用这套环境，执行结束后还原环境变量。其他电脑请安装 Rust stable（2024 edition）和 rustfmt、Clippy。Windows 推荐 MSVC 工具链、Visual Studio C++ Build Tools 和 Windows SDK。未安装本地工具时脚本使用 PATH 中的 Cargo。

从仓库根目录运行以下命令，每个常驻进程使用独立终端。

```powershell
# 终端一，Python 环境按根 README 初始化
uv run --no-sync pitchside-api --alarm-class board

# 终端二
./scripts/desktop.ps1 check
./scripts/desktop.ps1 build
./scripts/desktop.ps1 probe
./scripts/desktop.ps1 run
```

也可在 apps/desktop 直接运行 cargo run --locked。调试版本生成在 target/debug/pitchside-desktop.exe。默认连接 http://127.0.0.1:8000/api/v1/health。自定义端口时，服务增加 --port 8100，桌面端启动前设置 $env:PITCHSIDE_API_PORT = "8100"。probe 退出码 0 表示 API 就绪，1 表示连接或协议错误，2 表示端口无效。

## 扩展

- src/main.rs 负责启动和命令行探测。
- src/api.rs 只访问本机接口，按 [OpenAPI](../web/openapi.json) 定义响应和测试。连接超时为 3 秒。
- src/desktop.rs 只在 UI 线程更新窗口状态，后台线程通过消息通道传递结果。未来长视频任务应单独设计取消、进度和结果查询接口。

课程原有 PySide6 调试端位于 Git 基线 9bb7eed。课程 D9 的功能清单可作为后续开发参考。

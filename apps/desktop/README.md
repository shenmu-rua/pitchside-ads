# 足球场边广告栏 · Rust 桌面端

独立 Cargo 工程，采用 egui / eframe。工作台通过本机 API 导入素材、查看曝光、复核证据与交付报告。只运行桌面程序也能看到离线状态。

## 导入、复核和总结

从仓库根目录运行 `./scripts/desktop.ps1 build`。将 `PITCHSIDE_API_PORT` 设为本机服务端口，运行 `./apps/desktop/target/debug/pitchside-desktop.exe --live` 直接进入直播页。也可在「01 导入」点击「直播 URL」并粘贴可信 HTTP、HTTPS 或 RTSP 媒体直链。比赛网页、含账号密码或查询参数的地址不可用。临时直链需要本机管理员权限。点击「启动直播分析」，看到采样后用「结束并保留」进入复核。取消会放弃报告。

录像可拖入窗口，或用 `--import <录像路径> <图库ZIP路径>` 预填。录像进度预览需要 PATH 上的 FFmpeg。右侧「导入 ZIP」接受同目录的 gallery.json 与清单中的 PNG，可位于包根或 gallery/。留空费率只计算等效秒数。详见 [ADR 0053](../../docs/adr/0053-desktop-workflow.md)。

录像与本场 ZIP 一起导入时，自动启用[本场模板试算](../../docs/adr/0054-local-template-trial.md)。仅使用栏面和标志两个检测模型，跳过通用品牌检索和三模型补检。右侧可核对模板相关分、检查原图并修订。请核查图库是否覆盖当场广告，未收录的品牌可能漏检。移除 ZIP 后恢复服务默认流程。

在「02 复核」用时间轴定位，右侧按播放位置显示本段和全片核算。先处理未知品牌，再点击「确认复核 → 品牌总结」，可导出品牌估值表或撰写 AI 总结。修改要求和草稿在再次发送前请逐项核对。

### 隔离联调

在项目 Rust 环境设定上述端口、PITCHSIDE_PREVIEW_TEST（本机短片）及 PITCHSIDE_TEST_GALLERY（本场 ZIP），执行
`cargo test --manifest-path apps/desktop/Cargo.toml --locked desktop_round_trip -- --ignored --nocapture`。
额外设置 PITCHSIDE_FIXTURE_LIVE 为授权测试直链可改跑直播路径。两条路径均在隔离服务创建任务，只预览本机摘要。
使用 PITCHSIDE_TEST_JOB 和 PITCHSIDE_TEST_CSV 指定有品牌的已完成任务与新文件路径，将测试名改为 inspected_brand_csv 可核对导出。

服务启用[三模型补检](../../docs/football-vote-review.md)后，可在「证据复核」切换补检帧，在「核算修订」用「仅补检」筛选。图库近邻供参考，复核前不计品牌时长。

启用[录像内图形提示](../../docs/football-graphic.md)后，时间轴紫色标记表示图形相似候选。在「证据复核」切换图形帧，点击「核对」跳转到文字参考，再点「返回图形帧」回到原位置。在「核算修订」可用「仅图形提示」筛选，也可输入提示品牌编号。筛选基于原始记录，已修订的候选仍可追溯。

启用[赛事文字与几何模板](../../docs/football-shapes.md)后，几何模板直接标注来源，没有可跳转的文字参考帧。可在「核算修订」勾选「仅赛事文字」或搜索 fifa 查看被阻止的建议。该筛选与「仅图形提示」互斥。在可编辑且品牌为空的新修订草稿中，点击「填入提示品牌」可预填品牌，仍需核实证据、填写理由并保存。

在「证据复核」中，J 和 K 分别定位上一帧和下一帧原始待核证据。「区间」菜单可前后跳转到采样断档起点。当前修订有绑定候选的未结争议时，可从「未结争议」按编号跳转，时间轴空间充足时显示 V4 争议轨。已解决或未绑定候选的争议不会标记在时间轴上。

「核算修订 → 逐项复核」显示完整复核数与剩余数。勾选「仅未复核完」可保留尚未处理和只处理了部分区间的候选。新增区间默认定位第一个未处理时段。明确判为未知、排除、确认品牌都算人工处理，自动提示不计入。统计包含已应用草稿，保存前不会写入服务。

填写操作人和理由，预演重算，核对后确认保存。读取到同一录像紧接着的新版本且原始证据一致时，「修订历史」会显示保存前后的判定、时长与规则差异。点击变更时间可回到证据帧。若版本跳变，可重新读取修订日志并手动选择版本核对。

服务启用[提示过滤与比分条排除](../../docs/football-rejection-run.md)后，近邻被隐藏时可查看相似度不足、分差过小或颜色冲突的原因。比分条候选不进入品牌复核和计时。

## 播出总览

「曝光与复核定位」按当前修订的品牌有效时长展示前五名。点击时间码可跳转至该品牌首个有效区间、首个待识别区间或断档后恢复采样的位置。没有对应采样时不跳转。不同品牌的时长可能重叠。趋势图展示栏面占画面比例，品牌计时以服务端报告为准。

## 配置分析模型

从仓库根目录运行 `./scripts/report-api.ps1`，再打开桌面程序。以本机管理员身份进入「工具 → 报告模型设置」，无需先导入比赛。也可从「连接与授权」或已完成录像的「分析报告」进入。

使用本机 CUDA 训练环境时，改用 `./scripts/report-api.ps1 -Cuda` 启动。导入页固定使用出厂栏面与标志模型，默认 GPU，可用 PITCHSIDE_GPU_INDEX 指定设备。可先加 `-Check` 只检查环境。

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

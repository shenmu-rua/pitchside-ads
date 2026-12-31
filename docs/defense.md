# SIDELINE 场边视界 · 答辩演示

## 在答辩电脑上演示

双击 `SIDELINE-0.1.0-x64.msi` 为当前用户安装。桌面 **SIDELINE** 打开离线演示，开始菜单 **SIDELINE Report** 打开 PDF，**SIDELINE Studio** 打开分析工作台。安装包未签名。安装前可以用 `Get-FileHash .\SIDELINE-0.1.0-x64.msi` 与交付的 SHA-256 对照。要卸载时，在 Windows 已安装的应用中找到 SIDELINE - Pitchside Ads。

离线演示不联网，不调用模型。它包含葡萄牙对西班牙上半场第 693 秒起的 7 秒分析结果。1080p 原片按 4 Hz 采样，演示包使用 28 张 960×540 静音叠图。没有附送整场录像、推理权重、Python 服务、密钥或本机任务数据库。安装包含比赛画面，仅用于获准的本地教学演示。

## 三分钟讲解

1. **定位与识别。** 播放并暂停在 0.52 秒附近，展示场边的帝牌和雅迪。先分割栏面，再用旋转框和本场商业模板核对 LOGO 与品牌名。比分条、赛事标识和广告语不作为品牌。弱匹配仍可能进入待复核。
2. **计时与质量。** 拖动时间轴，解释同屏同品牌取质量最高的一处、时间取并集。右侧显示当前采样区间、面积、位置、清晰度和同屏干扰。不同品牌可以同时出现，因此不能把各品牌秒数相加当作整场覆盖时长。
3. **估值。** 点击 LUCI 定位其首次有效曝光。各段时长乘以质量系数再求和获得等效秒数。按[项目算例](football-exposure.md)每 30 等效秒 3,000 元试算，使用未舍入的等效时间计算，最后金额保留到分。缺费率时只报告等效时长。
4. **交付。** 点击「导出品牌估值表」，选择一个新的 CSV 文件名。打开开始菜单中的 PDF，展示来源、限制与版本信息。若要现场重跑或修改识别结果，使用下方的本机模式。

| 品牌 | 有效露出 | 等效时间 | 情景金额 |
| --- | ---: | ---: | ---: |
| 雅迪 Yadea | 5.520 秒 | 0.374805 秒 | 37.48 元 |
| 帝牌 Dipai | 4.760 秒 | 0.224862 秒 | 22.49 元 |
| LUCI | 1.480 秒 | 0.066799 秒 | 6.68 元 |

本场模板和质量权重未经跨比赛商业校准。以上是试算，不能作为合同报价、实际收益或模型准确率。答辩可引用[工程验收记录](engineering-audit.md)说明实测速度波动及局限。

## 在开发电脑上现场分析

从仓库根目录运行以下 PowerShell 命令。Check 在服务未运行时会启动本机 API。默认端口为 18759，脚本复用已运行的本机服务。独立安装的 Studio 默认使用 8000，现场运行请用脚本，以免连错服务。

```powershell
./scripts/defense.ps1 -Mode Check
./scripts/defense.ps1 -Mode Studio
```

核对录像、ZIP 和示例单价后点击「开始分析」。处理期间跟随进度预览。完成后在时间轴检查证据，必要时通过「核算修订」修改、填写操作人和理由、预演并保存。点击「确认复核 → 品牌总结」，导出 CSV 和完整核验包。后台归档完成前可先查看总结。AI 总结可以预览本机摘要，外部改写须先在「工具」配置模型并明确授权发送。直播仅保留入口，不列入答辩验收。

本机脚本依赖项目 Python 环境、CUDA、FFmpeg、`cache/speed-review` 工作区、`cache/reject/final.json` 指向的模型包、`cache/match-bv1es` 中的 workflow-sample.mp4 与 match-gallery.zip，以及 `cache/defense` 内的发行文件。缺少推理环境时直接用安装版桌面入口，或在已准备发行文件的项目中运行 `./scripts/defense.ps1 -Mode Replay`。

## 重新打包

在 Windows x64 的项目 Rust 工具链和 Python 3.12 环境中执行。打包器通过本机 API 读取已生成 PDF、无签认的首版教学任务。只接受指定样片、模板流程、28 个采样和上述情景费率。若任务重新生成，替换任务编号。发行物保存在被 Git 忽略的 `cache/defense`。

```powershell
cargo build --release --locked --manifest-path apps/desktop/Cargo.toml
uv run --no-sync python apps/desktop/packaging/build.py --port 18759 --job 7f4011c3ed97402f96ca68c616434272
./cache/defense/pitchside-desktop.exe --verify-demo
```

同一版本的重打包测试需先卸载原测试版本。安装器使用 Python 3.12 的 msilib。未验证其他 Windows 机器、全场实时处理、第三方直播和外部模型服务。

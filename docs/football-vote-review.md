# 三模型补检与桌面复核

基于提交 `218e74a` 的[离线对照](football-board-vote.md)，验证补检能否找回可读品牌，同时保留原始证据和复核前的品牌计时。若原框变化、补检框自动计时或报告无法重放，则不接受本次接入。机制见 [ADR 0045](adr/0045-football-vote-review.md)。

## 启用

按[品牌联调](football-brand-run.md)准备主模型、标志模型和 sponsors 图库，设置 `PITCHSIDE_FOOTBALL_MODEL_CONFIG`。选模表入选种子为 137。若工作区没有原始验证运行，需在模型配置的 `bundles` 中另加 `board-seed-42` 和 `board-seed-2026`，各自提供包路径 `path` 和清单摘要 `manifest_sha256`。可在保有运行记录的工作区打包到新目录。

```powershell
uv run --no-sync python scripts/package_football.py football-board-sn/train/20261227-010949-7b04 --calibration football-board-sn/mask-eval/20261227-013047-9261 --output cache/board-seed-42
uv run --no-sync python scripts/package_football.py football-board-sn/train/20261227-020101-0c21 --calibration football-board-sn/mask-eval/20261227-023037-8ad0 --output cache/board-seed-2026
$env:PITCHSIDE_FOOTBALL_VOTE_CHOICE = (Resolve-Path docs/soccernet-choice.json).Path
$env:PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO = '0.001'
$env:PITCHSIDE_FOOTBALL_EDGE_RECHECK = '1'
$env:PITCHSIDE_FOOTBALL_EDGE_REVIEW = '1'
./scripts/report-api.ps1 -Cuda
```

导入时选择主栏面模型、标志和图库。在「证据复核」跳转补检帧，在「核算修订」勾选「仅补检」，对照原图核对区间与品牌。无法读清的候选保留未知。修订后预览并核对同屏其他品牌的估值变化。

## 2026-12-29 录像联调

复用[品牌联调](football-brand-run.md)两段 WebM 与 15 品牌文字模板库。栏面和标志使用 CUDA，目标采样率 2 fps。Rust 客户端上传、读取时间轴并下载 ZIP，桌面截图检查第 250 帧，修订由隔离 API 脚本预览并提交。对两个任务的 R01 至 R03 分别核验清单、重放和事件语义。

| 录像及任务编号 | 采样帧 | 原始框（可复核） | 补检帧 | 补检框 | 补检中确认品牌 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 卡塔尔对厄瓜多尔 `7a02b2d79f034b13849c284969231415` | 44 | 2（2） | 2 | 2 | 1 |
| 德国对日本 `5d00f382dcba432dbdef2e911dc95734` | 154 | 42（29） | 10 | 17 | 7 |

198 帧的帧号、起止时间、掩膜摘要、栏面像素数、原切片和原框逐项与旧 R01 一致。两份新 R01 自动确认时长均为零。沿用原先 28 条复核，Codex 对照原帧局部和裁正图补充 8 条，操作者为 `codex-visual-review`。德国片中新增的 7 个可读框图库首选全部错误。例如第 450 帧 Hisense 首选为 QatarEnergy。卡塔尔片第 525 帧模糊，连同德国片另外 10 框保留未知。

| 品牌 | R02 最短 1 秒，计入秒数 | R02 情景金额（元） | R03 最短 1 毫秒，计入秒数 | R03 质量等效秒 | R03 情景金额（元） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 卡塔尔片 Hisense | 0 | — | 1.560 | 0.055192 | 5.52 |
| 德国片 Crypto.com | 9.000 | 83.62 | 11.467 | 1.082402 | 108.24 |
| 德国片 Hisense | 1.533 | 4.93 | 1.533 | 0.049289 | 4.93 |
| 德国片 Budweiser | 0 | — | 0.467 | 0.002762 | 0.28 |

假设每 30 等效秒 3000 元，按各段精确质量分数复算到分。卡塔尔片新增第 250 帧的 520 毫秒，三段分离，均未达到一秒。德国片仅复用原 26 条复核时，R02 预览仍为 9 秒、86.84 元。确认同屏 Hisense 后，干扰权重使 Crypto.com 降至 83.62 元。Budweiser 四框中三框因清晰度或面积被过滤，第 503 帧只在 R03 计入。不同品牌区间可重叠。

两段实际解码分别为 543/546、1151/1154 帧，报告保留覆盖不完整提示。缺少整场真值，以上仅验证复核流程与情景计算，无法证明召回率、无栏误报率或实际商业价值。未重新训练或使用正式测试集。运行数据仅保存在本机 `cache/vote-live/`，修订后下载位于 `edited/<任务编号>.zip`。

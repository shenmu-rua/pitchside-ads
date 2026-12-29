# 自适应采样和 OCR 实测

2026-12-29，基于 [8979baf 的跨帧版本](football-temporal-run.md)。目标是找回剩余 7 条正确提示，不改已有曝光，并在其他比赛按冻结参数记录漏识和误提示。参见 [ADR 0048](adr/0048-adaptive-ocr.md)。

## 本机启用

沿用上一阶段本机服务与图库设置。需要 infer 和 onnx 可选依赖。识别网络来自 rapidocr-onnxruntime 1.4.4 分发包中的 ch_PP-OCRv4_rec_infer.onnx，复用其内嵌字符表。运行时仅使用本地权重，SHA-256 为 48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b。以下为本次本机缓存位置，权重不入库。

~~~powershell
$env:PITCHSIDE_FOOTBALL_OCR = (Resolve-Path configs/football/adaptive-ocr.json).Path
$env:PITCHSIDE_FOOTBALL_OCR_WEIGHTS = (Resolve-Path cache/adaptive/engine/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx).Path
~~~

[配置](../configs/football/adaptive-ocr.json)限制每个任务最多处理 512 个候选。视觉首选分至少 0.40 且分差为正，品牌名去标点、转小写、加号展开为 plus 后至少 4 字符。首选和 OCR 一致、原帧平均字符得分达到 0.80 即停止，否则尝试前后 2、5、6 帧。相对时间不得超过 350 毫秒，归一化模板相关系数至少 0.78。两帧读到同一字符串才允许邻帧支持。长达 6 字符的品牌可容许一处等长替换，每次得分至少 0.65。原帧及补边视图不重复投票。主时钟不加帧，读取次数按候选和帧对计数，未把补边重试计为新帧。

## 原录像开发对照

巴萨对皇马任务 2fb024bb087b4b278c477016b8aee367，沿用 gallery:cup、比分条后过滤、三模型补检、跨帧配置。全片解码 44,059 帧，0.25 fps 采样 368 帧。与 dd96eb2662a8495787544e584210a0ff 逐框比较，四角与既有匹配完全一致，曝光报告除播出编号外一致，自动确认时长仍为 0。269 个拒识候选触发文字复查，共识别 1600 个裁剪，其中 1331 个来自邻帧。新增 18 个提示，逐框目视可对应原画面。

单次任务恢复全部 41 个历史目标，跨帧 32 个、原帧文字 6 个、邻帧文字 3 个。其中两个 AMC+ 在上一阶段靠单独的加密片段才找回。余下 7 个的明细如下。

| 原编号 | 源时间 | 目视品牌 | 支持方式 |
| --- | --- | --- | --- |
| 255 | 08:04 | Code Red | 第 14515、14514 帧均读作 code大ed，单字模糊，得分 0.671、0.665 |
| 280 | 08:52 | Yatekomo | 原帧 0.995 |
| 305 | 09:08 | AMC+ | 原帧 0.890 |
| 386 | 12:12 | Alyco | 原帧 0.992 |
| 501 | 14:56 | Dunkin | 第 26878、26882 帧精确匹配，得分 0.991、0.994 |
| 623 | 17:48 | Ebro | 原帧 0.806 |
| 690 | 19:12 | Yatekomo | 原帧 0.995 |

Code Red 依赖视觉首选与邻帧近似文字，不能当作精确读字。这 41 个均是已知目标，参与了方法开发。原 183 个库内抽查框正确提示由 134 增至 143，错误仍有 5 个，原 36 个库外框的错误仍有 3 个。

## 独立比赛验证

先固定以上识别参数，再以 gallery:sponsors 及同一对检测模型、补检与跨帧设置按每秒一帧处理。未套用巴萨转播布局。各片段按实际比赛分组，不把同场片段当两场比赛。独立性限于本轮提示规则开发，不能证明所有上游预训练数据不重合。视频取自 Wikimedia Commons 原文件，核对来源文件摘要。许可及署名见下表。未把录像、裁剪或测试帧加入图库。

| 素材与授权 | 任务编号 | 帧 / 栏面可见帧 | 原始候选 / 可送检 | 目视库内 | 正确 / 错误 / 无提示 |
| --- | --- | ---: | ---: | ---: | ---: |
| [英格兰对伊朗赛后](https://commons.wikimedia.org/wiki/Special:Redirect/page/125935790)，Mehr News Agency / Mehdi Mortazavian (uncredited)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 29bc70c1de8741b19aa6b5d9dea95d02 | 131 / 131 | 40 / 29 | 28 | 0 / 13 / 15 |
| [新西兰对加拿大 20](https://commons.wikimedia.org/wiki/Special:Redirect/page/74808464)，NaBUru38，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 5614812941514dbf879f02cc91764129 | 38 / 38 | 211 / 171 | 145 | 5 / 70 / 70 |
| [新西兰对加拿大 25](https://commons.wikimedia.org/wiki/Special:Redirect/page/74809154)，NaBUru38，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | de4803ae30334a4885dccaa4fbc2a1d9 | 46 / 46 | 161 / 136 | 100 | 17 / 47 / 36 |
| [德比郡对布莱克本](https://commons.wikimedia.org/wiki/Special:Redirect/page/157049180)，alemcgfcb.bsky.social，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 402de5d4258c491799059253f013a82d | 10 / 9 | 0 / 0 | 无 | 不计算 |

按原始候选索引先看无预测标签的裁剪图，再与输出对照。目视归属包含能从相邻图案辨认的部分品牌文字。只用能判断的库内框计算上表末列，包含未进入检索的框。无双人标注，不推断全画面漏检率。两段场外球迷和大屏录像被排除。现场远景与常规电视转播存在差异。德比郡片段没有标志框，不能证明无误检。

合计 273 个库内框有 22 个正确、130 个错误、121 个无提示。其中原有直接提示正确 21、错误 122，跨帧正确 0、错误 8，文字辅助正确 1、错误 0。39 个可判断库外框中 21 个被误提示。赛事文字、非广告和不确定框另列。当前视觉图库将部分 Kia 误认为 Hisense，将部分 McDonald’s 和 Qatar Airways 误认为 Budweiser，后续流程无法靠佐证错误的首选恢复真值。不建议在其他转播版本自动确认品牌。

## 独立读字诊断

看到失败后追加的探索对照，未用于上述独立验证。按报告参数重新解码已送检的四角框，直接以唯一的图库品牌名精确比对原帧文字，不使用视觉排名，不允许模糊字。可按下列方式在本机生成原包外的独立记录，变量分别指已解压报告、独立保存的清单摘要、原视频、同一图库以及新输出目录。

~~~powershell
uv run --no-sync python scripts/audit_football_ocr.py --bundle $bundle --manifest-sha256 $pin --video $video --gallery $gallery --weights $env:PITCHSIDE_FOOTBALL_OCR_WEIGHTS --target $target
~~~

两段新西兰对加拿大录像各命中 25 个，目视均正确，含 Visa 31、Qatar Airways 15、Coca-Cola 2、Wanda 和 Adidas 各 1。英格兰对伊朗未命中。结果是额外对照，不能与主流程相加，仍需新比赛检验。所有提示仅用于复核，不产生收入。

五个报告均经 Rust 客户端核对时间轴与 ZIP、标准库脚本清单核验和事件复算。本机逐框记录 cache/adaptive/review41.csv 和 cache/adaptive/matches.csv，后者 412 行，问号表示无法判断。两份文件 SHA-256 分别为 80e4ddd285349838f0699479e2ecb84035508490e1b34c2ae052967eb57efa55 和 d5e8084726b4cd212b8c4f1d8d0ab4cd45cae499468a2e8d490d8099e38e3f98。没有重新训练、更换生产别名或解封正式测试集。

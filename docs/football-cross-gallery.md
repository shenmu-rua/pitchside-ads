# 跨比赛图库的独立文字纠错实测

2026-12-30，基于 08c0452。方案见 [ADR 0049](adr/0049-cross-gallery.md)。旧版提示合并视觉首选、跨帧支持和自适应 OCR，按候选计一次。新版仅展示通过独立读字的提示。复核前均不计入品牌时长和金额。

## 旧错误去了哪里

本轮使用了[上一轮的失败样本与标签](football-adaptive-ocr.md)设计方案，这三段只能评估开发集变化。按候选 ID 和四角逐框配对，含补检。每行的三项依次为正确、错误、未知。

| 片段 | 本轮任务 | 库内框 | 旧版 | 新版 | 旧错误改对 / 转未知 |
| --- | --- | ---: | --- | --- | --- |
| 新西兰对加拿大 20 | dbe55a8a1f254628ba2eeb61ea5978ef | 145 | 5 / 70 / 70 | 36 / 0 / 109 | 27 / 43 |
| 新西兰对加拿大 25 | 27f3030b524c4bc198e10a32cf5b0eb8 | 100 | 17 / 47 / 36 | 41 / 0 / 59 | 24 / 23 |
| 英格兰对伊朗赛后 | 56275ae368b240d5937b65f67a577a96 | 28 | 0 / 13 / 15 | 0 / 0 / 28 | 0 / 13 |
| 合计 | 两场比赛 | 273 | 22 / 130 / 121 | 77 / 0 / 196 | 51 / 79 |

原有 22 个正确提示保住 13 个，损失 9 个。原先未知的框找回 13 个。以全部可辨认库内候选为分母，正确提示占比从 8.1% 到 28.2%。另有 39 个库外框中误提示从 21 降至 0，54 个赛事文字框从 28 降至 0。42 个无法判断、4 个排除框不参与准确性统计。相邻帧可能重复同一标志，不能由此估算整场曝光准确率。

其中 18 个被错认成 Hisense 的 Wanda 和 15 个被错认成 Wanda 的 Visa 被纠正。按目视标签统计，Visa 命中 31/47，Wanda 21/35，Qatar Airways 15/50，Kia 6/35，Adidas 2/16，Coca-Cola 2/79，McDonald's 0/11。后两者仍是主要难点。获选的读字结果中 23 个来自原图，33 个来自补边，21 个来自均衡化。多个视图可能同时命中，以上分布不能当作单项消融。

## 四场新比赛的独立对照

固定图库、别名和参数后，分别运行两种配置。先查看没有品牌预测的候选图，再比对结果。来源为 Wikimedia Commons 的现场短片，机位与专业直播不同。未将新画面加入图库。表内提示数包含无法判断的框。

| 片段与作者 | 解码 / 采样帧 | 候选 | 旧提示 → 新提示 | 旧任务 / 新任务 |
| --- | ---: | ---: | ---: | --- |
| [皇马对尤文，SdHb](https://commons.wikimedia.org/wiki/Special:Redirect/page/194493461)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 199 / 7 | 9 | 3 → 0 | 8915804519384caea972b9d6aa774161 / 220a209049124696917133eb524de161 |
| [法国对德国，Like tears in rain](https://commons.wikimedia.org/wiki/Special:Redirect/page/74624622)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 825 / 28 | 142 | 79 → 0 | 8cb417983aa840b39e8782be85cd2c2e / c10b073675db417eaedf8de5fbe28a36 |
| [基辅迪纳摩对贝尔格莱德游击队，Visem](https://commons.wikimedia.org/wiki/Special:Redirect/page/64843154)，[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | 313 / 11 | 13 | 6 → 0 | a4ae2a5c097247faa9c43866a14331c4 / e7e811328f4c4fbf9346ac230f02d483 |
| [乌拉圭对巴西，Jimmy Baikovicius](https://commons.wikimedia.org/wiki/Special:Redirect/page/20987519)，[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | 2111 / 71 | 0 | 0 → 0 | a87b44380fbf4bcd8e007bdfb004349b / bc85e70fb5424e47a6325b4f9fa72020 |

原文件按来源 SHA-1 校验。后面三段仅取视频流重封装为 MKV，基辅片更正异常标称帧率为 30 fps。样本主要是 VW.FR、法国队文字、FedEx 和 Amstel。基辅第 3、12 号框（零起算）太模糊，两个旧提示不判对错。余下 162 框均未见图库内品牌，旧提示 86 个，新提示 0 个。巴西片仅两帧检到栏面，无标志候选，不能计为成功拒识。独立样本集中在法国片，缺少可辨认的库内正例，无法验证跨场召回。下一轮需在不同比赛中同时收集库内与库外标注，尤其是图形和弯曲字标。

## 复现与核验

沿用[本地 OCR 权重](football-adaptive-ocr.md)和 gallery:sponsors（15 品牌、34 张参考图）。API 文件任务选择 bundle:board-main、bundle:logo-main、gallery:sponsors，栏面与标志走 CUDA，按 1 fps 采样。启用 EDGE_REVIEW 和 EDGE_RECHECK，BOARD_MIN_RATIO 为 0.001，VOTE_CHOICE 指向 docs/soccernet-choice.json，均使用 PITCHSIDE_FOOTBALL_ 前缀。对照启用 temporal-hints.json 与 adaptive-ocr.json。实验组在相同服务配置上增加以下变量后重启。

~~~powershell
$env:PITCHSIDE_FOOTBALL_CROSS_GALLERY = (Resolve-Path configs/football/sponsors-text.json).Path
~~~

[词典](../configs/football/sponsors-text.json)绑定图库及 PP-OCRv4 权重摘要。将品牌 ID 和别名转小写，加号转为 plus，去掉非字母数字字符，最少 4 个字符。Kia Motors 可匹配，单独 Kia 不匹配。三个视图中精确匹配且得分至少 0.80 的品牌必须唯一。仅对摘要匹配的候选图库取代跨帧和自适应文字提示。删除变量并重启即可恢复。没有更改模型别名、训练权重或正式测试集。

七段新旧结果的采样时间、原帧摘要和候选四角一致。逐份用 Rust check_recording 核对时间轴和 ZIP 摘要，再执行报告内 verify.py 和事件复算。去掉 video_id 后曝光报告相等，自动确认时长均为 0。另对加拿大 20 的报告在内存中分别篡改文字得分、品牌、单词、视觉首选和自动确认字段，五项均被拦截。

本机明细保存在 cache/general/，不随代码提交。comparison.csv 共 412 行，SHA-256 为 2e956db8b3899f2e4c97711665c0b50bc76cb697380c812b41c8b19f6848f8da。holdout.csv 共 164 行，SHA-256 为 f9275a8bd76cce5d4826c554b2152d448cf95580495cfb6ecebb377301a53fa9。前者先按目视分组过滤，再统计结果列，问号组无可判定真值。

# 录像内的图形提示与独立验证

2026-12-30，基于 a02aa87。**建议保留文字模式作为日常复核选项。图形补充仅作实验。** 本轮独立验证中出现两条新增误提示。详见 [ADR 0050](adr/0050-graphic-hints.md)。

## 开发目标

在三段开发片上，以相同采样、四角和人工标签比较。目标是在保留原有 77 条正确提示的基础上增加正确提示，且不新增已知误报。上一轮独立短片用于负例回归，新比赛在冻结参数后验证。仅用当次录像中的精确 OCR 建立临时参考，不导入旧截图或跨比赛传播。无文字参考和纯图形品牌可能无法召回。待复核提示不得改变曝光报告。

## 复现

沿用[独立 OCR 的服务和模型设置](football-cross-gallery.md)，同一 sponsors 图库，主栏面和标志模型在 RTX 4060 Laptop GPU 上运行，1 fps 采样，三模型补检。把以下变量设为实验配置后重启本机服务，恢复 sponsors-text.json 即可停用图形补充。两种配置均须单独启用。

~~~powershell
$env:PITCHSIDE_FOOTBALL_CROSS_GALLERY = (Resolve-Path configs/football/sponsors-graphic.json).Path
~~~

每个候选优先读字。不同品牌的高分文字冲突时直接拒识。最短边不足 6 像素或所有通道动态范围小于 16 的裁剪不作图形比较。在同一任务有明确文字的候选中按顺序最多均匀选取 128 个参考。原图及七种去边视图各缩放至 25 × 10，比较 240 位明暗和 240 位水平梯度符号。相似度由明暗一致率、梯度一致率和平均颜色相似度按 55%、35%、10% 加权。最大去均值色差上限 0.18，最低相似度 0.73，品牌间分差至少 0.04。只有一个合格品牌时用零作第二名分数。相似度不表示正确概率。技术实现和复核入口见[工作台说明](../apps/desktop/README.md)。

## 开发数据与旧片回归

| 片段 | 候选总数 | 可辨认库内框 | 文字正确 | 追加正确 | 任务号 |
| --- | ---: | ---: | ---: | ---: | --- |
| 新西兰对加拿大 20 | 211 | 145 | 36 | 9 | a701b80ee74f4f428763db2f2ebb8c3e |
| 新西兰对加拿大 25 | 161 | 100 | 41 | 23 | 8284c4920066424e92bbb5a6d83b17f0 |
| 英格兰对伊朗赛后 | 40 | 28 | 0 | 0 | b197afea94cb4c438f7e091bb5941805 |

273 个已知候选中，正确提示从 77 到 109（28.2% 到 39.9%），164 个仍未知。增加 Qatar Airways 14、Coca-Cola 10、Wanda 5、Adidas、Kia、Visa 各 1。原有 77 个全部保留，开发片无新增错误。Coca-Cola 从 2/79 到 12/79，McDonald's 仍为 0/11。全部增量来自同一场比赛，分母只包括已检出候选。

[上一轮四段负例](football-cross-gallery.md)的 164 框仍无提示，任务号依次为 2d553e6a18554a698ff82707a5a1b808、8e94e08da8714745a8f879255274f4c3、fd18aa45c961492d94b24e3c3f9ecd98、f32f6cb25c9b493a98f414220ba7bfe9。以上七段共 576 框，核对了源摘要、采样时间、原帧摘要、四角、原文字提示和剔除播出编号后的曝光报告，均与对照一致。

另复跑[德国对日本、卡塔尔对厄瓜多尔](football-brand-run.md)，任务 77bc3601a58e4b2c8f95078b1924456f 和 0eb32b1302e342589800ed68e1cf782e。分别检出 25 和 4 框，后者有 3 条 Hisense 文字提示，两片均无图形增量。

## 七场新素材

本轮使用与开发片不同的比赛。下载原件按 Wikimedia Commons 提供的 SHA-1 核对。哥伦比亚片仅取视频流重封装为 MKV。未用这些录像增加参考图库或调整阈值。采样列为采样帧数，括号内为检出栏面的帧数。

| 来源与作者 | 采样（栏面） | 候选 | 文字 / 图形 | 原片计时 | 任务号 |
| --- | ---: | ---: | ---: | --- | --- |
| [巴西对英格兰，Somos Leyendas Del Fútbol](https://commons.wikimedia.org/wiki/Special:Redirect/page/147201660)，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 63（42） | 0 | 0 / 0 | 1877 声明，1876 解码 | dafdde7bb4f04e288debef92b93d51d8 |
| [对巴伊亚的点球，MajorPrince](https://commons.wikimedia.org/wiki/Special:Redirect/page/137360905)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 7（6） | 0 | 0 / 0 | 189 帧通过 | c008d269b7af4c798c33bd478b61212d |
| [土超费内巴切进球，beIN SPORTS Türkiye](https://commons.wikimedia.org/wiki/Special:Redirect/page/120021296)，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 26（13） | 98 | 0 / 0 | 650 帧通过 | 147610d7616f41dba5aaf5afa6ac7ba4 |
| [贝西克塔斯对费内巴切，beIN SPORTS Türkiye](https://commons.wikimedia.org/wiki/Special:Redirect/page/119745134)，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 14（13） | 26 | 0 / 0 | 350 帧通过 | 30104cd32d8844cd93017b1e698c43d6 |
| [哥伦比亚对英格兰赛前，Voltmetro](https://commons.wikimedia.org/wiki/Special:Redirect/page/78903441)，[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | 4（3） | 0 | 0 / 0 | 100 帧通过 | a192d53a0dbd4254a4314160ac5fc3cc |
| [塞尔维亚对巴西赛前，Voltmetro](https://commons.wikimedia.org/wiki/Special:Redirect/page/70348413)，[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | 64（50） | 60 | 6 / 2 | 1600 帧通过 | 8a595608cb0748ec8d79ffa80cbc2a18 |
| [萨姆松体育对班德尔马体育，𐰇𐱅𐰚𐰤](https://commons.wikimedia.org/wiki/Special:Redirect/page/129631729)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 24（24） | 41 | 0 / 0 | 709 声明，708 解码 | 6f388e6581d24e4e81b7d14c1091c0f6 |

先观察隐藏结果的候选图，再核对提示。225 框中有 153 个库外框、27 个赛事文字框、17 个模糊框、11 个混合内容框、10 个疑似转播图形、2 个残缺 Budweiser 和 5 个清晰单品牌库内框。按目视分组，非双人标注。没有标志候选的三段不计拒识成功。

全部提示集中在塞尔维亚对巴西的赛前片。清晰单品牌框中 Hisense 命中 3/3，Visa 命中 1/2。另 2 个混合框读到 Visa，未计入清晰品牌分母。153 个库外框均无提示。候选 44 和 48 的 FIFA 字样错误匹配到第 200 帧的 Visa，分数为 0.750、0.763。图形阶段独立增量为 0 个正确、2 个错误。独立样本不支持把开发集的召回增量推广到其他比赛。后续应在开发数据上检验可读非品牌词的否决机制，并另取新比赛复验。

## 验证边界

16 份报告均完成 Rust 客户端时间轴与 ZIP 摘要检查及包内离线核验。新比赛中 5 份通过[原片逐帧计时核对](football-file-timing.md)，2 份因声明帧数不一致未通过。旧片中英格兰、基辅、德国、卡塔尔也有帧数不符。报告校验通过并不保证原片覆盖完整。未经人工确认均未产生品牌曝光或金额。没有整场双人计时真值。

在新西兰对加拿大 25 的报告副本上分别改变图形品牌、来源编号、相似度、分差、视图或自动确认字段，核验均拒绝。本机 cache/graphic/comparison.csv 和 independent.csv 的 SHA-256 分别为 f14fff18f773f290d3078b7e4286b2140ae27a86ce55b59c56a1ce0eaab0e5b8 和 09e2e3bd702ab37eef543e30b55b51caf78a56fde0d650d85d1d98f20b14f08a。素材、逐框表和报告不随代码提交。

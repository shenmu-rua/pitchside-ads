# 赛事文字、图形模板与细栏补检

以 9e6b9c7 为对照。开发目标为拒绝既有两个 FIFA 误认，同时在无文字参考的开发录像中增加图形提示。固定 sponsors-shapes.json 与补检配置后独立运行，比较相同输入的有效栏内标志、附加噪声与正确提示。新增框数量不能代表召回率，提示不影响已确认曝光。

## 启用与复现

沿用[录像内图形提示](football-graphic.md)的模型、图库、OCR 和本机文件流程。在启动 API 前配置下列选项。已有 sponsors-graphic.json 也启用赛事词排除，保留录像内参考。要复现旧基线须取 9e6b9c7 的配置与代码。

~~~powershell
$env:PITCHSIDE_FOOTBALL_CROSS_GALLERY = (Resolve-Path configs/football/sponsors-shapes.json).Path
$env:PITCHSIDE_FOOTBALL_VOTE_DETAIL = '1'
uv run --no-sync python scripts/football_shape_codes.py
~~~

末行只打印模板，可与配置中 graphics.shapes 逐项比较。两组三条纹和六组双拱图案由几何绘图生成，未截取测试图。使用 [ADR 0051](adr/0051-shape-review.md) 的证据优先级。赛事词为 fifa、fifacom、fifaworldcup、uefa、uefacom，最低文字分数 0.80。图形沿用相似度 0.73、分差 0.04、色差上限 0.18、录像参考上限 128。仅对原本可复核的框给建议。

本机 RTX 4060 Laptop，Torch 2.14.1+cu126，固定 1 帧/秒，bundle:board-main、bundle:logo-main、gallery:sponsors。沿用原模型输入及四角回映，未训练或更改模型别名。三模型选择表为 docs/soccernet-choice.json，可见比例 0.001，边缘复核与复检均开启。上述两项选项同时切换，属于组合回归。按原片 SHA-256、采样帧号、源时间、原帧摘要和四角匹配新旧框，用来源字段区分增量。边缘或[细栏补检](football-vote-detail.md)仍须复核。

## 回归与开发结果

沿用既有人工标签。新西兰与加拿大的两个片段来自同场。塞尔维亚与巴西的赛前片曾用于发现问题，现只作回归。原编号 44、48 的 FIFA 在第 1200、1225 帧均被排除，错误 Visa 提示从 2 个降至 0 个。全片 18 个赛事文字框被排除，保留 6 个文字提示，其中仍有混合框。

| 片段 | 候选变化 | 原任务 | 本轮任务 |
| --- | --- | --- | --- |
| 塞尔维亚 | 60 → 72 | 8a595608cb0748ec8d79ffa80cbc2a18 | 780a18911ef54f3f829bcfdb0f433ac8 |
| 英格兰赛后 | 40 → 43 | b197afea94cb4c438f7e091bb5941805 | bd2178c2774b46c5aa66593a0782f060 |
| nz | 161 → 161 | 8284c4920066424e92bbb5a6d83b17f0 | 96aa76d1283546d78d6a5a4573624df5 |
| canada | 211 → 212 | a701b80ee74f4f428763db2f2ebb8c3e | bcbc4e1d21fc41f8bb1c13e0624ac5e3 |
| 温布利 | 0 → 0 | dafdde7bb4f04e288debef92b93d51d8 | cc65b7e822f840688752d86bddd9e1e2 |

固定 273 个已有库内候选，正确提示从 109 个增至 123 个（39.93% → 45.05%），旧正确提示全部保留，错误 0 个，未提示 150 个。麦当劳从 0/11 到 6/11，Adidas 从 3/16 到 11/16。新增 14 个都来自模板。另有一个新增 Kia Motors 框获正确文字提示，不并入旧分母。英格兰另增 3 个残片，塞尔维亚新增 12 个框含赛事文字和残片。上述比例仅描述已检出且人工标记的候选。

修正来源分类文案后再次运行，四份 frames.json 与上表相应任务逐字节相同。英格兰 b4bd9860aaf8440a830ae2b8ad1a3b01 的录像文字参考与模板提示分别为 0 和 6，canada 9cb183b6b21642beaabe5d0cb7b4b472 为 9 和 8，nz e41e45174f0649a8b973c3af7bdaa030 为 23 和 0，塞尔维亚 cd112f401acb4188b79882eb2617ca7b 两者均为零。桌面端 bc630a3 分别用英格兰、塞尔维亚执行 13 个画面只读截图检查，未替代真实操作者的争议保存与签认验收。

## 冻结后五场独立短片

来源均为 Wikimedia Commons，按原始文件大小与 SHA-1 核验。下表署名链接指向原文件页，许可为 [BY 3.0](https://creativecommons.org/licenses/by/3.0/) 或 [BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。仅在本机解码与分析。

| 比赛或片段与作者 | 许可 | 采样 | 候选变化 | 声明与解码帧数 | 原任务 → 本轮任务 |
| --- | --- | ---: | ---: | --- | --- |
| [巴萨女足对沃尔夫斯堡，Jordi Roca](https://commons.wikimedia.org/wiki/Special:Redirect/page/133587268) | BY 3.0 | 22 | 20 → 20 | 1262 / 1242 | f065ecf674bb4bf29e31f9cbbc380c20 → f5685ef79755440fb6953ab6d600e2f4 |
| [萨姆松对 Göztepe，𐰇𐱅𐰚𐰤](https://commons.wikimedia.org/wiki/Special:Redirect/page/197709466) | BY-SA 4.0 | 14 | 160 → 160 | 816 / 815 | 5a5f39f76dfb43bca697349327c17834 → 945584687f0c46bfab67e5daf65a0da8 |
| [萨姆松对 Shkëndija，𐰇𐱅𐰚𐰤](https://commons.wikimedia.org/wiki/Special:Redirect/page/185109803) | BY-SA 4.0 | 26 | 112 → 112 | 758 / 758 | 5889e8e5d6f4473f8ad86623cb481cde → b720de3767084a789cbadc46bc62f916 |
| [Kayseri 进球，beIN SPORTS Türkiye](https://commons.wikimedia.org/wiki/Special:Redirect/page/119743031) | BY 3.0 | 82 | 211 → 220 | 2028 / 2027 | edd7d97cc0bf433f9a309dd53a361d44 → fe69443a9189457fa0b65a2aefdbead4 |
| [Sivasspor 进球，beIN SPORTS Türkiye](https://commons.wikimedia.org/wiki/Special:Redirect/page/119660361) | BY 3.0 | 56 | 37 → 39 | 1392 / 1392 | 08043859fb4146d59f356cc3b64171a8 → d3d3d8a58d6148ab87d867f814e6efae |

200 个采样帧保留全部 540 个旧框，新增 11 个。Kayseri 第 525 帧新增 Kiğılı 和 İBF 两处可读字标，第 1075 帧为电话号码残片，第 1400 和 1425 帧共六个滚动文字残片。Sivasspor 第 100 和 500 帧分别为重复图案和车辆图像，品牌不确定。两组均无品牌提示，未得到足以验证模板召回的独立正例。不能据此宣称零误报或跨场召回提高。

共十份本轮任务经 Rust 客户端读取、导出、校验摘要和标准库离线核验。配对表 1039 行，SHA-256 为 20d75de794381881a8537de978ae15281d536804ea65248fc74561806be4ff08。确认时长均为零。未知时长在塞尔维亚、英格兰、Sivasspor 分别增加 1、2、2 秒，等量减少空栏时间。五场独立片中仅 Shkëndija 和 Sivasspor 通过原片时间核对，另三场帧数不符，不能用于严格计时验收。缺少整场逐帧真值，无法据此推断商业价值。

## 追加独立验证，两段世界杯现场录像

沿用 d40b5f0 的识别策略，未用两段新录像调整配置、参考图或阈值。两段均仅跑新方案，未并入五场配对统计。两份核验包经 Rust 客户端和标准库离线验证。两个任务均无已确认品牌。

- [瑞士对波黑，Alexis Doine](https://commons.wikimedia.org/wiki/Special:Redirect/page/194106933)，[CC0](https://creativecommons.org/publicdomain/zero/1.0/)，原片 SHA-1 为 8352cdc28cbe544ce9015b2b49601f8a95b23a61。任务 ed852da030c94f788bbf864199c5235c，60 帧通过时间核验，2 个采样均有栏面，标志候选为零。极短远景无法证明无广告。
- [荷兰对突尼斯，elisfkc3](https://commons.wikimedia.org/wiki/Special:Redirect/page/195213564)，[BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，原片 SHA-1 为 7770c91328dcf54415343090768b5d0c4ab146a5。任务 b63d4dc00eaa4615addd8aeca595a5a0，3840 × 2160，声明 1924 帧、解码 1923 帧，严格计时不通过。65 个采样中 64 个有栏面，461 个候选中有 104 个补检框。12 个文字、81 个录像参考和 1 个几何模板提示。按品牌分为可口可乐 82 个、Visa 11 个、Adidas 1 个。

在读取该任务候选前按原片选取三个时点，人工指定清楚可辨的三条纹中心，略过明显遮挡和裁断。任一原图四角形包含该点即算覆盖，重叠框仅计一次。该诊断不评价框的贴合程度，未覆盖全片，也不能替代 OBB AP。

| 秒 / 帧 | 人工中心坐标（像素，原点在左上） | 四角覆盖 | 正确提示 |
| --- | --- | ---: | ---: |
| 10 / 300 | (88,1474) (1974,1412) (2058,1412) (2144,1412) (2232,1412) | 1/5 | 0/5 |
| 30 / 900 | (374,1410) (485,1406) (1228,1392) (1306,1389) (1382,1390) (1907,1409) (2470,1437) (2974,1462) | 0/8 | 0/8 |
| 50 / 1500 | (566,874) (1096,850) (1604,822) (2108,804) (3064,770) (3534,750) | 4/6 | 0/6 |

在 19 个点中，14 个无框覆盖，另外 5 个有框但没有正确提示。第 900 帧有栏面却没有任何标志框。逐项查看提示裁剪图和可疑帧上下文发现两处问题。OCR 拦住了 5 个 FIFA，但第 59 秒 frame:1769:logo:3 的模糊 FIFA 仍被第 540 帧的 Visa 参考误导。第 61 秒 frame:1829:logo:3 误把栏面上方的模糊区域当作 Adidas，主栏面覆盖约 2.3%，质量支持像素为零。两处均未计入曝光。当前不能启用自动确认。下一轮应另取开发样本验证远景小标志召回、运动模糊时的文字拒识和几何模板的可见支持条件，保留这两场的冻结结果。

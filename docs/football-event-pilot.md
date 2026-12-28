# 两段真实录像的品牌正例计时核查

目标是找出复核后仍漏计的时间，以及漏计期间系统记录了什么。基线是[两段原始任务](football-brand-run.md)的自动结果 R01。R02 加入视觉复核并采用默认最短 1000 ms，R03 在相同复核记录上改为 1 ms。三版均以目标 2 fps 分析。核验要求为逐版重放通过、标注正例与报告覆盖及缺口守恒、没有证据的时间不补算。本次只做诊断，不更新费率、模型或历史任务。

## 标注范围

原片、授权和任务来源见[录像记录](football-region-validation.md)。基于提交 `6f256c9` 的本机报告。Codex 看过上轮复核结果后，以 OpenCV 顺序解码原片，按帧跟踪指定广告位，在连续缩略图上检查品牌可见性。按实际 `opencv_pos_msec` 计时，区间左闭右开。局部遮挡时要求品牌文字仍可辨认。跟踪仅为方便看图，未用跟踪结果填充模型输出。德国片段在快速摇镜期间发生跟踪漂移，保留稳定窗口。卡塔尔的最后一帧没有下一帧实测时戳，排除估算尾段。

| 原任务 | 指定位置和品牌 | 帧序号 | 毫秒窗口 | 可见秒 | R01 自动 | R02 复核 | R03 短曝光 | R03 漏计 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 德国对日本 | 近侧 Crypto.com，部分遮挡 | [120,300) | [8000,20000) | 12.000 | 0 | 2.000 | 3.467 | 8.533 |
| 卡塔尔对厄瓜多尔 | 远侧左端 Hisense | [0,542) | [0,21680) | 21.680 | 0 | 0 | 1.040 | 20.640 |

单人辅助草稿协议 `single-placement-pilot-v1` 只在指定窗口记录指定广告位，窗口外均标为未复核。两张表以 `assisted` 记录，不是双人盲标。窗口边界截断了真实事件，不能用于频次、负例、全场计时精度、外推金额或阈值选择。每品牌按时间并集比较，同品牌可能出现在不同位置，报告不具备位置级归因。勿将本草稿用于要求穷举全品牌的事件研究。

## 漏计区间与排查顺序

R03 德国片段缺口为 [8000,8533)、[9000,10000)、[11000,11533)、[12533,13533)、[14000,17000)、[17533,20000)。其中全帧状态 `no_logo` 共 8000 ms，`no_board` 共 533 ms。卡塔尔片段缺口为 [0,1000)、[1520,8000)、[8520,21680)，全部为 `no_logo`。两段合计漏计 29173 ms。由 R02 放宽时长门槛仅增加 2507 ms。

全帧状态不证明目标广告位已被正确分割或完整搜索。部分采样帧存在被忽略的连通区域。后续应在独立开发数据上分开检查栏面覆盖、切片覆盖和标志检测，避免将漏计都归因于品牌检索。新旧图库的独立对照见[图库扩充](football-gallery-expanded.md)。

## 复核方法

本机 `cache/brand-next/` 下的 `ger-truth.json`、`qat-truth.json` 为标注草稿，`ger-r1.json` 至 `ger-r3.json` 及 `qat-r1.json` 至 `qat-r3.json` 保存结果、源视频、标注及清单摘要。原始录像、图片、运行目录均不提交。核验器校验清单、重放报告并核对比赛、播出、源视频摘要、时基与范围。使用先前留存的清单摘要，示例如下。

```powershell
$jobs = 'cache/brand-p0/review_workspace/var/football/jobs'
uv run --no-sync python scripts/evaluate_football_events.py coverage --bundle "$jobs/7584234a32d14500b7c6b6871f759b49/reports/r3-d84adaeacba940f9" --truth cache/brand-next/ger-truth.json --manifest-sha256 fd4e5de942729fb3958f2062019737a1490dc6133b32fae7e3b0a0bb759585a1
uv run --no-sync python scripts/evaluate_football_events.py coverage --bundle "$jobs/af01d563c5794a3a81a3cce670c467b8/reports/r3-312be1479c494f1c" --truth cache/brand-next/qat-truth.json --manifest-sha256 baad9d72e62a18f3c36e8ca7883553502e401dc5db2c2744c0c66881235ec733
```

`coverage` 保留报告中的复核决定，按正例输出覆盖与漏计，缺帧单列为 `unobserved`。两张标注表未仲裁时拒绝计算。原有 [run 命令](football-event-study.md)仍按研究计划分析原始自动预测，两种口径不能合并。

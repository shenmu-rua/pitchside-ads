# 无栏补充评估的 CPU 复核

在已有成功的 `mask-negatives` 归档后，从项目根目录运行以下命令。将 `RUN_ID` 换成该次补充评估的实际运行编号。

```powershell
uv run --no-sync python scripts/verify_board_negatives.py football-board-sn/mask-negatives/RUN_ID
```

脚本只读本地文件，不加载预测器，不执行推理，不领取新凭据，也不调整模型、设备或阈值。复核需要保留权重、模型卡、发布数据、原始索引掩膜、验证归档、固定清单和八张原始 JPEG。正式发布版本还需保留选模时的 Git 提交及该阶段已有的执行凭据。

脚本先检查验证归档与冻结配置，通过 `football_holdout.audit()` 核对正式选模和执行凭据后，再校验八帧输入及归档。每张 PNG 都须为与原图等大的单帧灰度二值图。脚本从像素重算逐帧、分场和合计计数，核对逐帧记录、报告、摘要与运行输入。

成功时退出码为 0，标准输出为一行 JSON。`empty_false_positives` 表示至少有一个前景像素的帧数，`false_positive_pixels` 为全部误报像素数，`matches` 按比赛列出同口径计数。证据缺失或不一致时返回非零退出码和错误信息。

这八帧来自两场比赛，含同镜头相邻帧，只报告清单内计数，不能估计总体误报率，也不并入正式测试指标。复核可确认归档内部的一致性，无法独立证明某份掩膜确由模型生成或每张原图都没有广告栏。

合成回归可用 `uv run --no-sync pytest -q tests/eval/test_verify_board_negatives.py` 单独运行。

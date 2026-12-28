# 弱栏面预测的可选过滤

## 开发对照约定

原流程有一个前景像素就计入整段采样时长。本实验检验增加最低面积占比能否抑制零散误报。事先在开发工作树登记画面占比 0.001，要求无栏代理误报帧减少、原图正帧全部保留。若正帧被删，不推荐该值。试验只更改可见性后处理，沿用校准后的概率阈值。正式测试集、补充无栏清单和联调录像均不参与筛选。

对 SoccerNet-Banner 验证集的 100 张 1920×1080 有栏原图，复用获选模型原图预测。每张另取一个 960×540 无栏开发窗口，按左上角纵坐标 540、270、0 依次检查各排，每排横坐标依次为 480、0、960。选择首个不含标签索引 1 的窗口，双线性放大到原幅，用同一模型与校准重新推理。`valid/004.png` 无可用窗口，跳过。裁剪改变了视野与纹理，两组画面同源，窗口不能代表独立比赛或曝光时间真值。

## 单模型配对复算

| 原图分组 | 正帧保留 | 原图全局 IoU（前后相同） | 无栏窗口 | 误报帧数（前 → 后） | 误报像素（前 → 后） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 球网与遮挡 | 56/56 | 0.8707 | 56 | 19 → 5 | 38,483 → 31,734 |
| 遮挡 | 44/44 | 0.9186 | 43 | 12 → 4 | 54,444 → 52,654 |
| 总计 | 100/100 | 0.8957 | 99 | 31 → 9 | 92,927 → 84,388 |

整帧误报从 31.31% 降至 9.09%，减少 22.22 个百分点。误报像素只减少 9.19%。例如 `valid/024.png` 的窗口误报 31,440 像素，仍被保留。使用方还需评估远景小广告栏被过滤的代价。该对照没有重测正式无栏集，不改写正式成绩。

模型为 `fusion_tilt` 种子 137，长边 1536，原概率阈值 0.15。训练引用 `football-board-sn/train/20261227-013143-2240`，训练提交 `ea3b19c`，验证引用 `football-board-sn/mask-eval/20261227-020001-d874`。训练权重、配方、数据及划分指纹可从该验证目录的 `metrics.json` 和[选模记录](soccernet-choice.json)复查。仅评估入选模型，不推断跨种子表现。

开发窗口来自改名前工作树的本机 GPU 运行，缓存 `cache/brand-p0/dev_visibility.json`，SHA-256 为 `df5248ab195c6ba9c922ed68841e92c8ef4cbcc77e961c9402bcfeed2c31b113`。在 Pitchside 基线 `f6fa0b4` 上增加本插件后，逐行比对原图记录与 `predictions.jsonl`（SHA-256 为 `c648e738c59ffe6fd372745118e200fcc6e68a1c0a2f2c20cd9504a2a7e707ee`），再将缓存中每行的 `predicted_pixels`、存在时的 `negative_pixels` 分别与 2,073,600 一并传给插件。该回读没有重跑网络。复算代码在项目根目录执行：

```python
from pathlib import Path

from pitchside_ads.common.fileio import read_json
from pitchside_ads.football.registry import STAGES

rows = read_json(Path("cache/brand-p0/dev_visibility.json"))
gate = STAGES.get("board-visibility")(min_area_ratio=0.001)
for key in ("predicted_pixels", "negative_pixels"):
    values = [r[key] for r in rows if key in r]
    kept = [n for n in values if gate(n, 1920 * 1080)]
    print(key, len(values), sum(n > 0 for n in values), len(kept), sum(values), sum(kept))
```

## 接入与核对

传入 `AnalysisConfig(board_visibility={"min_area_ratio": 0.001})`。默认 `None` 保持原口径。参数须在 (0, 1] 内。等于门槛时保留整幅掩膜，低于门槛时清空本帧用于计时、定位、叠图及导出的掩膜，观察时长不变。逐帧的 `board_visibility` 保留原像素数、门槛及是否被过滤。摘要注明过滤数量和远景漏计风险。启用试验规则的结果保留未完整校准标记。

用 `uv run --no-sync pytest -q tests/football/test_analysis.py` 核对阈值边界、参数、标志与图库调用、计时、掩膜文件和历史默认行为。

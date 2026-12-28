# 栏内标志的可见质量

## 目的与验证

按品牌在同一画面出现的次数直接相加，会把两块同品牌牌面重复计时。这里保留各候选的质量依据，供[曝光核算](football-exposure.md)在每个时间段取同品牌最优的一处。它是可复算的项目试算规则，未针对人眼可辨认度或市场价格校准。

合成验收要求可见面积等于掩膜与四边形交集，中心度关于画面中心对称，清晰度不把遮挡边缘当作文字，四个权重和总分均在 [0,1]，预览与正式核算同口径。真实视频验证需使用独立的人工可辨认度标注，对照原始露出秒数和质量加权秒数，分遮挡、模糊与同屏多品牌报告误差及参数敏感性。未做此验证前不能以试算分数证明传播效果。

## 使用

```python
from dataclasses import asdict
from pitchside_ads.football.exposure import Rules
from pitchside_ads.football.registry import STAGES

measure = STAGES.get("visibility-quality")()
rules = Rules()
q = measure(image, mask, logo.quad, rules=rules, other_brands=0)
facts = asdict(q)
```

传入原帧 Pillow RGB、相同高宽的二维 bool 可见掩膜和 `board-logos` 输出的原帧八个四角点坐标。对重复、低覆盖或越界等待复核候选仍须执行上游筛选。测量函数不决定品牌，不读取检测置信度。只把 `q.area_ratio`、`q.position`、`q.clarity` 填入曝光 Candidate 的同名字段。图像本身不进入测量结果。

## 参与计算的量

- 面积。原四边形连续面积为 `quad_px`，按像素单位方格与实际掩膜交集得到 `visible_px`。覆盖率 `coverage = visible_px / quad_px`，面积占比 `area_ratio = visible_px / (宽 × 高)`。面积权重为 `min(1, area_ratio / rules.full_area_ratio)`。遮挡与画外部分已从面积中扣除，不再乘一次覆盖率。
- 位置。用原四边形面积质心 (x,y)，不随遮挡孔移动。令 d 为向量 (2x/宽−1, 2y/高−1) 的长度除以 √2。中心度 `position = max(0, 1−d)`。位置权重为 `rules.position_floor + (1−rules.position_floor) × position`。
- 清晰度。只取四边形内且整个 3×3 邻域的像素中心都落在可见区域的像素。在原分辨率 8 位灰度图上计算两个方向的 3×3 Sobel 梯度，各除以 8。`edge_rms` 为梯度模长的均方根，`clarity = min(1, edge_rms / full_edge_rms)`。试跑满分参考值 `full_edge_rms=32.0`，单位为每像素灰阶变化。支持像素数 `support_pixels` 低于 `min_support=1` 时依据不足，清晰度置零并标记。低纹理、噪声和压缩伪影可能影响结果。
- 干扰。`other_brands` 由调用方传入当前时段除该品牌外通过筛选的不同品牌数，默认 0 只预览单品牌情景。干扰权重为 `1/(1 + rules.clutter_penalty × other_brands)`。同品牌多处不增加干扰，未知品牌不计入。

`weights` 和 `quality` 是四项预览权重及其乘积。正式核算按复核后的有效品牌集合重新计算干扰和同品牌择优，禁止把预览权重再次作为原始测量值输入。`version`、`parameters` 和 `calibrated=false` 一并保存，便于回查规则。

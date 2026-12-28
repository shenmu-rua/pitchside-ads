# 足球标注交换

本次覆盖指南 D2 的一行一框 CSV、DOTA 四角和 Label Studio 人工标注。已有标准为 ADR 0013、0014 和 0016，保持平台 Sample、Obj 和原有样本指纹算法不变。全部测试通过读写注册表运行。输入均为本地数据，标注人员编号只作溯源。

## 验收口径

- 用同一组合成样本，从 VOC 和 CSV 各读一次，按样本身份逐项比较。原平台往返测试也必须同时通过。分别覆盖负样本、尚未标注、中文、重名目录、EXIF 旋转和小数坐标。
- DOTA 必须保留四角顺序、难例和框类型。坏角点、用错标注、身份冲突或忽略标记不明时停止。对只有水平框的样本也必须通过原平台的通用往返测试。
- Label Studio 不把预标注或已取消标注用作人工完成结果。多份人工结果只允许显式指定或自动选择唯一真值。记录选择人、时间和理由。两份普通人工标注未裁决时拒绝继续。
- 仅使用离线合成数据。未据此宣称在真实球赛、指南所举安全帽数据或远程标注站点上的通过率。

## 接入和复现

仅用于已授权的独立开发数据。用 `uv run pitchside data new myboards --format csv` 生成配置，核对目录、任务、类别及划分后再转换。可选读取器为 `csv`、`dota`、`label_studio`，新增写出器为 `csv` 和 `dota`。复现命令为 `uv run pytest tests/data/test_football_formats.py tests/data/test_round_trip.py tests/data/test_registry_cmd.py tests/data/test_convert.py`。

### CSV

UTF-8，写出带 BOM。表头为 `image,label,x1,y1,x2,y2`，单位为显示方向、从零起的绝对像素。若存在难例或人群，再加 `difficult,crowd`，取 0 或 1。图片可用相对路径或唯一的路径后缀。无目标行只填图片，尚未标注则省略该行。建议保持 `missing_label: unlabeled`。禁止把空类别和有效框同时给同一图，拒绝非有限或退化框。用此格式会失去轮廓和关键点，返回的转换说明会统计。可能被电子表格执行的文本不允许写出。

### DOTA

`images/比赛/帧.jpg` 对应 `labelTxt/比赛/帧.txt`，支持 `imagesource:` 和 `gsd:` 文件头。每行依次写八个绝对像素坐标、无空白的类别名和 0/1 难例。四角须沿周界依次给出，支持非矩形凸四边形。拒绝未映射的忽略标记（例如 2），避免悄悄计成普通目标或负样本。空文本是无目标，缺文本按 missing_label 处理。多轮廓须先裁决，crowd 和关键点不写入并计数。由水平框生成的四角，另在 `pitchside-dota-hbb.json` 里记录行号及标注内容指纹。外部工具忽略这个文件即可，若修改了文本须先复核该索引，删除索引再导入会将所有行视为原生四角。原生 DOTA 只读标注，不把图源与地面采样距离纳入训练样本。

### Label Studio

原始任务数组中需要 data.image、annotations。支持相对路径或本地文件映射，上传路径只取已存在的唯一文件名，绝不访问远程服务。人工完成项需提供 id、completed_by（或其中的 id）、带时区的 created_at 以及 result 列表。读取百分比矩形和四角，按左上角恢复旋转矩形，再依据声明尺寸校正 EXIF。整图 rotation 未还原、非四角、多类别和未知结果类型会中止导入。仅人工提交的空数组标为无目标。

多份候选先按根目录 `label-studio-selection.json` 的裁决，例如 `{"game-02/f.png": 105}`。没有裁决时选唯一的 ground_truth 或唯一有效人工标注。重复编号、指定的标注被取消或多份普通结果均需人工复核。原始标注保留在输入目录，审计记录另存于该输入目录以外，不写进公开导出或训练清单。

```python
from pathlib import Path
from pitchside_ads.data.convert.registry import READERS

source = READERS.get("label_studio")(Path("data/raw/myboards"))
source.save_decisions(Path("runs/audit/myboards-choices.json"))
```

审计记录包含已选人员编号、创建及更新时间、候选编号、裁决原因和结果指纹，不复制邮箱或远程图片地址。复验时应连同输入目录、裁决文件、审计记录和数据版本一并核对，平台按样本内容计算的指纹不能代替标注人员溯源。

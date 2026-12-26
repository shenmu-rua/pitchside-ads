# 复算单权重镜像和双权重平均

此诊断只接受 `docs/soccernet-validation.yaml` 中的 `tune` 与 `union_edge` 三种子验证校准。使用原图概率，未改动模型、归档、正式选模和测试流程。校验归档时只读验证标签和验证掩膜。重建时另需本地训练权重与验证原图。无需下载模型或指定设备。

## 从既有计数复算

在项目根目录运行。将 `$snapshot` 指向此前保存的 JSON，`$fp` 取独立留存的 `counts_fp`。结果以单行 JSON 写到标准输出。计数指纹核对输入一致性，不能证明不可信文件的来源。

```powershell
Get-Content -LiteralPath $snapshot -Raw -Encoding utf8 | uv run --offline --no-sync python scripts/replay_board_fusion.py --from-counts $fp
```

脚本将核验每份验证归档，按训练记录配对种子，检查输入指纹、帧顺序、计数上下限与阈值单调性。复算不会执行网络或读取原始 RGB。

## 从原图重新生成计数

仅在需要独立重建时运行。须安装训练依赖，使用可信的本地权重。准备一个新文件路径 `$snapshot`。CPU 每帧执行 9 次前向，100 帧共 900 次。输出仅含计数、来源和报告，无图片、权重或连续概率图。

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
uv run --offline --no-sync python scripts/replay_board_fusion.py --rebuild | Set-Content -LiteralPath $snapshot -Encoding utf8
uv run --offline --no-sync pytest -q tests/eval/test_replay_board_fusion.py
```

## 口径

T 为单次微调模型，E 为边界加权模型。ET 等权平均两者。TF 对 T 的原图和水平翻转分别预测，恢复原图尺寸后将镜像结果翻回并等权平均。每种方法只在平均后使用 `>=` 阈值。

- `chosen` 对每个种子按 19 个阈值选总交并比最高者，同分取较高阈值。`fixed30` 和 `fixed45` 固定在 0.30 和 0.45。`leave_one_out` 仅在其余帧重选阈值，权重不变。
- `side_recall` 统计面积至少 8,192 像素、主次轴均方根比至少 4、绝对倾角至少 8° 且接触左右任一边界的真值八连通域。`side_frame_iou` 使用包含这类连通域的整帧。
- `paired` 按后一方法减前一方法计算。三种子共享帧级有放回抽样，`p95` 为 10,000 次重采样的 2.5% 与 97.5% 分位数，仅描述当前帧和已选权重，无法据此推断跨比赛表现。

# 工作区容量和可选保留计划

## G04 容量分析与预检

按数据集、阶段统计 runs 下的逻辑字节数。读取文件元数据与模型卡，不加载权重或解码图片。建议只列同一版本中可供进一步核对的成功训练 PNG，排除模拟和带别名的模型。实际内容一致性由[输入副本归档](training-inputs.md)单独复核。目录含硬链接、稀疏文件或压缩文件时，逻辑字节数与占用磁盘空间可能不同。

~~~powershell
uv run --no-sync pitchside storage usage
uv run --no-sync pitchside storage usage --dataset board
uv run --no-sync pitchside storage preflight board@0123456789ab --copies 2 --reserve-mib 1024
~~~

按完整发布版估算每份训练副本。在仅复制训练与验证分区的临时训练器上，加 --train-val 排除测试分区。估算包含每文件 4096 字节余量，以及每批次默认 64 MiB 保留量。不含独立权重、追踪工件或框架缓存，应根据实验额外预留。shortfall_bytes 大于零时，命令返回失败。该命令独立执行，不变更训练参数、配方和运行记录。

## G05 可选保留计划

模型选择、论文和复现各自可能依赖历史实验。保留计划独立于训练和输入归档。仅对固定的数据集版本、任务和类别顺序内的成功、非模拟训练排序。默认指标越大越好，越小越好的指标需加 --lower。缺失或无效指标不参与排序，不移动。每组至少保留 --keep 指定的数量，并保留边界并列项。该排序只读取注册指标，操作者仍需确认协议和输入尺寸可比，不能通过测试集成绩选模。

自动保护以下记录。

- 带别名、阈值、导出、保护或发布标记的模型，以及权重路径异常或权重缺失的模型。
- 在工作区根目录 Markdown、docs 与 configs 下常见明文文档、其他运行记录及模型卡、归档清单中以完整运行编号引用的训练。
- 通过 --protect 登记的完整编号。工作区外文档、二进制论文、简称和隐藏引用需要显式注明。若有未核对的外部引用，请保留原实验。

仅预览候选。以下是合成编号示例。

~~~powershell
uv run --no-sync pitchside storage retain board@0123456789ab --metric iou --keep 3
~~~

经授权后，逐项列出允许移入回收区的编号。显式候选、保护清单和排序参数均参与摘要计算。请审阅 move、ranking、not_ranked 与 logical_bytes，明确批准后才传入带 --allow 的最新预览摘要。

~~~powershell
$choice = @('board@0123456789ab', '--metric', 'iou', '--keep', '3', '--allow', '20261226-110000-f001', '--protect', '20261226-110000-f002')
$decision = uv run --no-sync pitchside storage retain @choice | ConvertFrom-Json
$decision
~~~

执行方式为在同一条带 --allow 的预览命令后追加 --apply 和已核准的完整摘要。获准编号必须与最终移动集合完全一致。持有工作区维护锁后再读取引用和指标，资料变化则终止。工具仅通过现有回收机制移动完整训练目录，模型卡、权重、指标与日志一起保留，不清空回收区。仅移入回收区不会释放本机空间，reclaimed_bytes 恒为零。用 pitchside trash list 查看，用 pitchside trash restore 批次编号 恢复，不覆盖同名文件。保留试验记录时应优先只归档已验证的冗余输入，不执行模型移动。

## 合成验收

在独立工作区验证分组占用、低容量返回码、别名排除、指标方向、并列、引用保护、显式批准、锁内变更、完整回收和恢复。只有预览前后所有资料不变，回收和恢复后目录逐文件摘要相同，且保护项从未移动，方可通过。不以真实模型或当前实验执行回收验收。

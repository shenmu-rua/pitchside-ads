# 训练副本的容量检查与还原

每个保留完整输入的训练会复制一次发布目录。发布版、模型卡、原始素材、权重、逐轮指标和框架缓存需要长期保留。只处理明确选中的多个成功训练，且仅处理与同一锁定版本逐字节相同的 PNG。基线为每次完整保留，评估用输入字节数、唯一内容字节数和恢复后逐文件 SHA-256、修改时间和模式核对。容量按文件逻辑字节估算，实际空间还受分配单元、元数据和文件系统影响。

## 先核对，再显式操作

停用可能修改这些目录的第三方程序。只在本地可信工作区使用。运行编号必须完整且互异，至少选两次，不自动挑选。命令中的数据集和编号均为合成示例。

~~~powershell
$selection = @('board@0123456789ab', '--run', '20261226-110000-f001', '--run', '20261226-110000-f002')
$preview = uv run --no-sync pitchside storage archive @selection --details | ConvertFrom-Json
$preview | Select-Object dataset, runs, sha256, input_bytes, unique_bytes, estimated_savings_bytes, required_bytes, available_bytes, shortfall_bytes
~~~

预览不写文件。审阅清单、可用空间和运行范围后，独立保存完整摘要。实际归档需要再传入该次预览的摘要。资料或修改时间变更会使预览失效。归档将独立保存一套唯一内容，预留复制、清单、目录和 64 MiB 余量。空间不足时停止。

~~~powershell
uv run --no-sync pitchside storage archive @selection --apply $preview.sha256
uv run --no-sync pitchside storage verify $preview.sha256
uv run --no-sync pitchside storage restore $preview.sha256
uv run --no-sync pitchside storage restore $preview.sha256 --apply
~~~

仅允许 v3 或更新的 YOLO 版本。检查数据与处理指纹、划分、质检和完整导出，再核对成功状态、训练阶段、运行引用、模型卡、数据版本及指纹。拒绝模拟、别名指向的模型、不完整输入、硬链接训练副本、目录联接、符号链接、额外文件流和不可核实的文件系统。发布版可能与原始素材共用硬链接，仅只读比较。路径限制为每个运行的 data/{train,val,test}/images/ 下的已登记 PNG。缓存、标签及所有模型产物留在原路径。

## 断电与恢复

受保护的 .pitchside/input-archives/ 下按清单摘要前 24 位建立独立目录。其 manifest.json 与 objects/ 中的内容按完整摘要核对。清单记录每个运行、原相对路径、大小、摘要、修改时间和文件模式。归档使用独立文件，恢复时每份训练副本也各自独立。普通权限模式和修改时间可还原，不保存创建时间、访问时间和自定义 ACL。归档不得放在同步盘或不受信任的共享目录。它不能替代异机备份。

归档清单及内容先写入新目录，刷盘、原子发布并逐一回读后才创建回收批次。移动前再核对每份输入，移动后随时可从回收批次还原。每个回收文件与已发布原件、独立副本和清单再次相符才释放其冗余内容。专用流程不清空其他回收批次。开始、完成、中断或恢复记录追加到 .pitchside/history.jsonl。操作锁覆盖归档、恢复、工作区重置和清空回收区，在进程退出时自动释放。系统锁不能控制外部手工改写，操作期间须保持目录静止。

- 在发布独立归档前中断，原副本未移动。核对空间及已有临时目录，再重新预览。
- 移动或释放期间中断，先用保存的摘要执行 storage verify。用 trash list、历史和命令核对对应批次，仅对这次批次执行 pitchside trash restore 批次编号。然后使用上面的 storage restore 预览缺件；核准后加 --apply 还原。即使回收批次已清除，独立归档仍然可用。
- 恢复中断，重新预览并执行相同恢复命令。已恢复且大小、摘要、模式、修改时间相符者跳过，有冲突则停止，绝不覆盖。恢复需要原训练记录、模型卡和父目录仍在，独立核验不需要原件或业务数据。若实验整体已进入回收区，先还原对应实验。

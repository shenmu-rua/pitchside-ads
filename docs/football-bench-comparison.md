# 足球验证精度、单帧时延与进程资源

沿用[正式测速协议](football-bench.md)。这里只提供测量和只读复核工具，不发布实测数字，也不改变原测速命令、选模规则和测试计次。硬件采样覆盖推理调用，训练资源曲线另行采集。

## 先审查已有记录

以下 PowerShell 变量都应填入完整运行引用，格式为 `数据集/阶段/运行编号`。按参数顺序列出，不排序。可先传一个引用诊断缺项。

```powershell
uv run --no-sync python scripts/compare_football_bench.py $oldBenchA $oldBenchB --format markdown
```

复核器先确认训练来源和独立验证分区，再调用原专项验证复核器和原测速复核器。逐项校验数据版本、权重、参数、阈值、预测及掩膜、逐帧计时和一致性标记。只读路径不加载预测器，不领取测试凭据。平台的完整性检查可能读取发布树中的文件以计算摘要。专项复核限于验证图、验证掩膜和验证标注。

旧 `football-bench` 的板卡名称或逻辑设备号不足以证明来自同一设备。旧记录各自展表并标记 `hardware_profile` 缺失，历史分割验证无内置预测摘要时另记 `validation_original_hashes`。不能给旧记录套用当前主机指纹。缺失的读数在 JSON 中为 `null`，在表格中显示为 “—”。拒绝来源错配、测试分区、模拟数据和不完整归档。原测速与其资源运行不能重复计入。

## 在同一台机器重测冻结候选

按原协议选择同一任务的候选，再测速度。停止其他训练和推理，记录供电、功耗策略和散热状态。保持设备、软件版本、代码快照和测试文件一致，每条命令单独启动进程。第一次先关闭资源轮询。

```powershell
uv run --no-sync python scripts/profile_football_bench.py $modelA --calibration $valA --sample-ms 0
uv run --no-sync python scripts/profile_football_bench.py $modelB --calibration $valB --sample-ms 0
```

各次标准输出 JSON 的 `ref` 是新 `football-profile` 引用，`benchmark` 是原始 `football-bench` 引用。用前者作同机对照。分割默认预热 15 张、遍历 3 次，标志默认预热 15 张、遍历 10 次。`--formal` 核对已登记发布版本、CUDA、预热与遍数，分割 100 张，标志 13 张。`--strict` 要求证据完整且只有一组。两者可叠加。默认输出 JSON，包含完整条件、差异字段、引用和各项摘要。

```powershell
uv run --no-sync python scripts/compare_football_bench.py $profileA $profileB --formal --strict --format markdown
uv run --no-sync python scripts/compare_football_bench.py $profileA $profileB --formal --strict
```

- 测量条件包括任务和几何、数据版本和划分、验证输入字节和顺序、预热、重复、批量 1、关闭半精度、计时边界和同步、运行环境与提交、主机名指纹、CPU 和线程数，以及 CUDA 时的 GPU UUID 指纹、容量和 TF32 标记。记录测量前后两个快照。采样周期、后端和实际读到的传感器集合也须匹配。缺少必要硬件信息、TF32 开关前后改变或启动采样却无记录时，单独展示。
- 训练架构、权重体积、输入长边、镜像、预筛、NMS 和验证阈值属于候选配置，保留原值，允许不同。由此得到的是完整候选方案的差异，不能单独归因于网络结构。时延从本地路径到 CPU 上的最终几何，包含解码和后处理，不含模型加载。标志只代表已裁剪图像。
- 分割主指标为验证集全局并集 IoU，标志为四角点 AP50–95。首行作对照。主指标差为当前值减对照值后乘 100，单位为百分点。均值和 P95 变化为当前耗时除以对照耗时后减 1 再乘 100，正数表示更慢。帧率比为当前串行帧率除以对照帧率。重复遍历不增加独立验证样本量。

## 可选采样与开销对照

单独测同一模型和同一次验证，先关后开。`--overhead` 要求两次独立测速且其余条件相同。此处以 250 毫秒为示例。

```powershell
uv run --no-sync python scripts/profile_football_bench.py $modelA --calibration $valA --sample-ms 250
uv run --no-sync python scripts/compare_football_bench.py $profileA $profileASampled --formal --overhead --format markdown
```

每个资源运行另存 `config.yaml`、`run.json`、`metrics.json` 和 `resources.jsonl`，用摘要绑定原测速和验证结果。比较时重算采样区间、进程时间和最大读数。原始采样保留相对时刻、传感器读取时间和累计进程 CPU 时间。相邻点的 CPU 百分比按实际间隔计算，首点留空。单个逻辑核满载记为 100%，多线程可超过 100%。关闭轮询时仍记录整个窗口的进程 CPU 总占用。

- 资源窗口从启动采样前至采样线程退出，覆盖原测速调用，含准备、预热、一致性校验和原始归档。`call_ns` 单独记录原函数用时。进程 RSS 和已知 CPU 温度源依赖可选的 psutil。CUDA 采样记录 PyTorch 当前已分配显存及可用的 GPU 温度。各项保留有效读数个数。读不到温度、显存、内存时不补零。
- 采样最大值可能遗漏瞬态峰值。测速主表单列预热后重置的 PyTorch 显存峰值。采样过慢时跳过已错过的时刻，保留实际间隔的最小值、中位数和最大值。读传感器耗时合计除以窗口时长只说明读取占比。开关配对的时延变化还含机器负载、缓存和温度变化，建议交替重测并保留全部配对。
- 主机名和 GPU UUID 仅以摘要保留。主机名可复用，摘要无法证明物理设备、功率、频率、温度或并发任务在两次测试之间恒定。`--formal` 只核对原协议字段，不能据此把启用采样的测量当作无采样结果。报告真实结论时附运行引用、采样设置和机器状态。

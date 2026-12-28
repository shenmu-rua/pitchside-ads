# G23 独立栏面分割基线验证方案

在已知既有栏面验证结果后提出。新增分支的真实训练、速度和精度尚未测量。本方案只对固定验证集做探索性比较，不修改既有选模协议，不进入正式测试候选，不读取测试真值或申请测试计次。先提交协议与实现，再开始首轮真实训练。

## 要检验的问题

只保留自监督视觉特征并训练一个线性分割头，能在原图上恢复多少可见广告栏？直接对照为同长边 960 的 `union` 和 `fusion`，按同一种子配对。前者有可训练的 YOLO 卷积编码器与多尺度解码器，后者额外融合冻结的语义特征。这里完全移除 YOLO 编码器、检测头和多尺度解码器。网络、预训练来源与可训练参数量同时变化，不能将结果解释为某个模块的独立增益。原融合组仍单独计入消融。

## 固定实验

- 发布版本 `football-board-sn@f0ada83eb26d`，沿用原有按比赛冻结的划分。训练器只收临时训练与验证副本，平台前后深度核验可读取整套发布文件的字节。每轮按原训练顺序生成方法和同一种子执行水平翻转、缩放、平移、±4° 旋转及颜色扰动。保持原并集真值生成方式。
- 复用[语义融合实验](football-context.md)的离线 DINOv2 ViT-S/14 读取器。仅使用 `models/pretrained/dinov2-small.bin`，发布修订 `ed25f3a31f01632728cabb09d1542f84ab7b0056`，88,297,097 字节，SHA-256 为 `1051e25b2ed69ddad24f3c41e7b6eed6e7f7d012103ea227e47eb82e87dc2050`。预检与读取时核对内容，仅反序列化张量。训练、验证和回读都不下载文件。无法排除预训练中存在相似的转播画面。
- 等比缩放 RGB 后居中补到 32 的倍数。标准输入 544×960，冻结分支抗混叠缩放为 476×840，以 14×14 图块得到 34×60 网格。去掉分类标记，拼接第 6、12 层分别经末层归一化的空间特征，共 768 通道。每格共享一个有偏置的线性映射，输出 256 个数，按行优先重排为对应的 16×16 像素。无额外激活、跳连、局部图像输入或预筛。22,056,576 个参数冻结，只有 196,864 个参数参与训练。网格边界可能产生周期性误差，应保留失败样本。
- 固定种子 42、137、2026，各自独立开始。80 轮、批量 4，每轮 25 步，共 2,000 次更新。BF16 前向、FP32 损失，前景权重 2 的二元交叉熵加整批 Dice。只对线性头执行 AdamW、梯度裁剪和指数移动平均。峰值学习率 0.001，预热 3 轮，余弦衰减至峰值的 5%。其余值见[配方](../configs/train/football-board-sn-probe.yaml)。
- 每轮在缩放后的验证图上对移动平均权重用固定阈值 0.5 算全局并集 IoU，最高者胜，平手保留较早轮次。最佳权重包含冻结分支及线性头，回读无需原始预训练文件。训练追踪和可信回读仍核对预训练来源。重跑沿用 `pitchside train rerun`，由锁定配方和输入摘要从头复现，不从某轮优化器状态续跑。
- 对每个种子的最佳权重执行同一 `mask-eval` 验证。FP32 单次前向，不开镜像。先撤去补边，再将概率双线性还原至原图。原图阈值从 0.05 到 0.95，步长 0.05。以全局 IoU 最大者选阈值，平手取较高值。报告全部三次全局 IoU、正帧平均 IoU、漏检正帧和空帧误报，列均值、样本标准差、同种子配对差。没有空帧时误报率留空。只在三个种子均通过训练、追踪和逐帧复核后汇总，失败和重试保留原因及引用。
- 速度另用组内验证全局 IoU 最高者，平手取较小种子。与旧候选在同机器、相同软件环境、相同批量 1 和验证输入顺序下重测，预热 15 张、100 张验证图各 3 遍。分别列均值、中位、P95、峰值显存、权重字节数和训练参数量。速度不参与选模，不跨机器排名。

## 实验前的隔离检查

```powershell
uv run --no-sync pitchside registry list trainers
uv run --no-sync pitchside registry list predictors
uv run --no-sync pitchside registry doctor
uv run --no-sync pitchside registry check football-board-sn
uv run --no-sync pytest -q tests/models/test_board_probe_network.py tests/train/test_board_probe.py
uv run --no-sync python scripts/smoke_board_probe.py --device cpu
uv run --no-sync python scripts/smoke_board_probe.py --device 0
```

单元测试使用合成输入和合成状态，不需预训练文件。后两条独立验收命令需要已核对的本地 DINOv2 权重，使用随机 RGB 和掩膜。CPU 运行小尺寸 FP32，显卡运行 544×960、批量 4 的 BF16。检查头部更新、冻结张量、原图概率与独立权重回读。合成验收不能证明真实数据表现。

## 真实运行入口

准备完上述条件后顺序执行。以下展示单个种子，另两次分别把 `$seed` 换成 137、2026。`$trainRef` 和 `$valRef` 都填写各次完整运行引用，避免使用会变化的别名。可信回读只用于本机自产权重。

```powershell
$seed = 42
uv run --no-sync pitchside train check football-board-sn-probe --set framework.seed=$seed
uv run --no-sync pitchside train run football-board-sn-probe --set framework.seed=$seed
uv run --no-sync python scripts/verify_training.py $trainRef --trusted-checkpoint
uv run --no-sync python scripts/evaluate_board_masks.py $trainRef --part val --device 0
uv run --no-sync python scripts/verify_football_eval.py $valRef
```

本组输入规格已通过模型卡固定。勿对稠密模型设置实例 NMS、最大框数或预筛阈值。独立运行时延的步骤见[原测速约定](football-bench.md)。若中断，保留原记录并先定位技术原因，再由 `uv run --no-sync pitchside train rerun $trainRef` 创建新的运行。对照时记录代码提交、原始引用、追踪状态和所有重试。

# 0027 模型导出：结果放在训练运行里，先核对再使用，引擎与运行环境绑定

- 状态：已采纳
- 关联阶段：D7（第 1、2、4～6 步）

## 背景
导出的文件随手放在桌面上，过两周不知道它是哪个模型、用什么参数导出的；导出后结果变了也没人发现；
TensorRT 引擎拷到另一块显卡上，报一串看不懂的错误。

## 决定
- 导出也是关于模型的知识：导出器（`models/exporter.py`、`models/exporters/`）和预测器一样放在模型归档模块，做成注册表 `EXPORTERS`。
  导出器声明可选依赖、能导出哪种预测器的模型（`accepts`），以及导出的文件用哪个预测器运行（`predictor`）。
- 导出结果放进训练运行的 `exports/`，和模型的来历待在一起；模型说明的 `exports` 记下格式、文件、md5、参数、工具版本、运行环境。
  导出先写进临时目录，成功才移入；Ultralytics 会把结果写在权重旁边，所以在权重的副本上导出，原来的权重不动。
- 导出之后先核对：原模型和导出的模型预测同一批测试图，比较配上的框、框的偏移、置信度差，写进导出记录；精度要用 `pitchside eval run --predictor` 重新评估。
- TensorRT 引擎记录编译时的显卡型号与 TensorRT 版本；加载前比较当前环境，不一致就提示重新编译。
- `pitchside model bench` 用 D0 的 benchmark 比较各后端单张图的耗时分布，记录为一次运行。
- 可选依赖分三组：`export`（导出用）、`onnx`（只运行 ONNX）、`tensorrt`（有 NVIDIA 显卡时）。
- `tensorrt` 组只写 TensorRT 和 Ultralytics。CUDA 版 PyTorch（Windows 上 PyPI 的是 CPU 版）和半精度要用的 ModelOpt（TensorRT 11 起）
  取决于这台电脑的显卡驱动，不写进所有人共用的锁文件：在编译引擎的那台电脑上用 `uv pip install` 补装，之后的命令写成 `uv run --no-sync`；
  要回到锁文件的状态，执行一次 `uv sync`。少装了什么，导出器在编译之前就说清楚。

## 备选方案
- 导出文件放在单独的 `models/exported/`：和来历分了家，D5 已经否定过同样的做法。
- 把 CUDA 版 PyTorch 锁进 `tensorrt` 组：没有显卡的人也要多下几个 GB，而且只对应一种驱动。
- 导出后不核对：导出出错（算子不支持、预处理不一致）要到现场才发现。

## 后果
- 每个模型可以有多条导出记录（不同格式、不同尺寸）；同一个文件名重新导出时覆盖原来的文件和记录。
- TensorRT 部分需要 NVIDIA 显卡才能实际验证；没有显卡时用测试覆盖逻辑，只做 ONNX。
- 实测过的组合（Windows 11，RTX 5070 Ti Laptop，驱动 591.91）：torch 2.14.1+cu130、tensorrt 11.5.0.63、ultralytics 8.4.237、
  nvidia-modelopt 0.49.0、onnx-graphsurgeon 0.6.1、onnxscript 0.7.2、onnxconverter-common 1.16.0、polygraphy 0.53.6、lief 1.0.0、cppimport 26.4.17。

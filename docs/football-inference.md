# 在本机复现一张图的预测

需要 Python 3.12 和安装了训练推理依赖的项目环境。新环境从项目根目录运行 `uv sync --locked --extra train`。命令行默认使用 CPU，兼容的 CUDA 环境可显式传入 `--device 0`。只加载自己训练或确认来源可信的权重。摘要用来发现文件错配，不能证明第三方模型安全。

## 从已有模型包推理

离线机器需预先备好匹配版本的项目代码和已安装依赖。以下单图命令在独立进程中运行，首次加载预测后端前关闭 Ultralytics 的联网探测和自动安装，配置写入临时目录，用完即清理。直接在其他 Python 进程里调用库函数时，由宿主在导入 Ultralytics 前设置 `YOLO_OFFLINE=true`、`YOLO_AUTOINSTALL=false` 和可写的 `YOLO_CONFIG_DIR`。

```powershell
uv run --offline --no-sync python scripts/predict_football.py $bundle $image --choice $choice --output $newDir
```

把 `$bundle` 指向包含四个文件的模型目录，`$image` 指向本地单图，`$choice` 指向独立保存的选模 JSON，`$newDir` 为包外尚不存在的结果目录。对内部候选做验证复现时可以省略 `--choice $choice`。无需原训练日志、数据集或追踪服务。仅对有使用权限的图片操作，保留的测试图仍由[一次性评估](football-ablation.md)处理。

- 栏面模型输入完整转播画面。输出 `mask.png`，单通道 0 为背景、255 为可见栏面。叠图在掩膜内着色，保留内部空洞。面积占比用可见预测像素除以整帧像素数。
- 标志模型输入已经裁好的广告栏图片。输出四角点和置信度，坐标按裁剪图左上角为原点，横向向右、纵向向下，每个点依次记录 x 和 y。无检出时列表为空。未提供品牌识别、自动裁剪或整帧回映。
- 共同输出 `overlay.png` 和 `prediction.json`。JSON 含图像原文件摘要、校正方向后的宽高、权重、清单和校准文件摘要、阈值来源、实际设备、参数及结果文件摘要。提供独立选模 JSON 时还记录该文件的 SHA-256。亮色轮廓和分数字样仅用于显示。换设备或底层算子可能改变边界像素与阈值附近的检出。
- 接受单帧 PNG、JPEG、BMP、WebP 或 TIFF。按 EXIF 方向校正并转换为 RGB，忽略透明通道。普通正向 RGB PNG 直接读取，其他图先在临时目录保存相同方向的无损 RGB PNG，使推理和叠图对齐。结束后只发布结果，不附原图副本。叠图仍包含画面内容，按原图授权范围保存。

## 从已归档的工作区打包

```powershell
uv run --no-sync python scripts/package_football.py $model --calibration $validation --choice $choice --output $bundle
```

两个运行引用都写全，分别是训练运行和该模型的专项验证。打包时查原记录并回读生成的包。文件为原始 `best.pt`、只保留验证阈值的 `model.json`、原样复制的 `calibration.json` 和三个文件的 SHA-256 清单 `manifest.json`。不修改训练归档或生产别名。加上独立选模记录后，还会比对被选训练、校准、权重、阈值、数据集及划分指纹。

对两份预注册发布版本，提供 `--choice` 时还会离线复算完整三种子选模表和镜像对照，核对获选行、统计量及选模指纹。仅保存获选行的摘录不能代替完整记录。复算只检查记录和模型包的一致性，不会启动正式测试或核实该文件来自哪个 Git 提交。

打包会逐字节保留权重，以便和独立选模记录核对。Ultralytics 的原始权重可能含训练目录绝对路径、训练曲线和 Git 元数据，模型卡及校准记录也会保留运行标识。接收端推理无需这些目录。分发前请核对接收权限和元数据，改写权重会导致原选模摘要失效。

# 足球课程后端源码交付包

\`scripts/package_football_source.py\` 生成一个可离线核验的后端源码包，用于课程答辩交接和独立审查。包是**源码交付物，不是可运行安装器**，不会携带训练数据、原始视频、模型权重、模型输出、运行目录、MLflow 数据库、凭据、依赖目录或第三方受限素材。

## 固定范围

构建器只从指定 Git 提交读取以下内容：

- \`src/odplatform/\` 的 Python 核心库
- \`apps/api/src/odp_api/\` 的 Python API 后端
- Python、uv 工作区和 API 依赖声明
- 足球项目工程说明、D10 部署要求和相关架构决策
- 构建器自身及根目录协作说明

前端 \`apps/web/\`、Rust 桌面端、\`data/\`、\`models/\`、\`runs/\`、\`var/\`、\`.venv/\`、缓存、构建目录和未列入白名单的新增文件均不会进入包。白名单按精确路径和两个源码前缀匹配，未知文件不会被自动收录。

## 构建与核验

在干净 Git 工作区执行：

\`\`\`powershell
python -B scripts/package_football_source.py build \`
  --commit "$(git rev-parse HEAD)" \`
  --output .\dist\football-backend-source.zip
python -B scripts/package_football_source.py verify \`
  .\dist\football-backend-source.zip \`
  --sha256 <经独立渠道取得的摘要>
\`\`\`

构建器固定来源提交，按 POSIX 路径排序，所有文件和清单使用固定时间、固定 ZIP 存储方式及 SHA-256。构建失败时不会留下半成品。核验器不解压文件，拒绝目录穿越、重复成员、符号链接或其他非普通文件、附加文件、修改过的字节、非固定元数据和不在白名单内的路径。没有外部可信摘要时，核验结果只说明包内一致，不能证明来源真实性。

## 移机边界

接收端需要自行安装 Python 3.12、uv 及锁文件声明的依赖，并另行准备有授权的数据、模型权重、字体、GPU 驱动和运行工作区。包内代码不会下载权重、访问网络或自动启动 API。运行前应在新的目录中解压源码，使用 \`uv sync --locked --all-packages\`，再按 README 和 D10 文档执行本地检查。课程包不包含安装器、容器镜像或生产配置。

本轮验证只覆盖离线白名单收集、固定 ZIP 构建、清单哈希核验、恶意成员拒绝和合成 Git 提交上的重复构建一致性。没有访问正式仓库数据、模型、GPU 或网络，也没有声称完成目标机器安装、真实训练或推理结果一致性。

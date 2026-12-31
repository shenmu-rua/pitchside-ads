# 场边视界 · 足球广告核验工作台

基于 YOLO 的足球比赛场边广告栏检测与等效媒体价值评估系统的设计与实现

## 交付边界

以第三方核验人员为主要使用者。把录像拖入 Rust 桌面端，或从获准直播源开始记录。分析完成后自动生成事实报告和可定位的证据，复核人处理未识别片段，出具人按合同冻结版本，双方核对同一份内容后分别决定是否接受。单张图片仅用于定位诊断。仅计算边线和球门后的广告栏。

这份清单将 93 个工程任务与原指南的 66 项扩展分开记录。多个扩展可以共用一个组件。指南 G58–G66 保留原编号，交互放在 Rust 桌面端。既有 Web 工程仅做接口兼容检查。

| 当前状态 | 工程任务 | 指南对照 | 登记标准 |
| --- | --- | --- | --- |
| 已完成 | 67 | 7 | 该行范围已有实现及列明的证据。测试层次见证据列 |
| 部分完成 | 15 | 32 | 已有一部分，尚缺完整操作或对照材料 |
| 开发中 | 1 | 7 | 正在编码、接入或复核，暂不计完成 |
| 待实测 | 4 | 0 | 需要独立实测、外部输入或正式验收 |
| 待开发 | 6 | 12 | 尚无可验收实现 |
| 暂缓 | 0 | 6 | 受优先级、设备或研究价值限制推后 |
| 不适用 | 0 | 2 | 与足球广告核验无关，保留编号说明边界 |

P0 保障从导入到验收的基本流程，P1 提高可用性及论文证据质量，P2 为可选研究。课程平台能力不计入原创。组件通过独立测试后，桌面交互和真实验收仍分别登记。命令和目录相对工程根目录，common、data、train、models、eval、infer、football 和 cli 模块前加 src/pitchside_ads/。

## 实验与使用限制

已完成[弱栏面过滤](football-board-visibility.md)、[标志复核带](football-logo-review.md)及[品牌图库和估值联调](football-brand-run.md)的阶段性验证。新增[图库对照](football-gallery-expanded.md)、[德国片纠错与杯赛复测](football-broadcast-gallery.md)、[跨场拒识诊断](football-brand-calibration.md)、[比分条与拒识复验](football-rejection-run.md)及[两个窗口的计时核查](football-event-pilot.md)。自动确认仍关闭。双人独立标注、仲裁和全场多采样率对照尚未完成。

固定数据版本为 football-board-sn@f0ada83eb26d 和 football-logo-ee@2f4c5d36ca44。广告栏保留官方 100 / 100 / 100 划分，缺少完整比赛标识，不能据此断言严格跨场互斥。标志按 4 / 2 / 2 场比赛划分，训练侧只有 19 张、69 个框。

以下统计来自 20 个完成全部三个种子的验证组。原图掩膜全局 IoU 由 75.91% 提升至 88.49%，相差 12.58 个百分点。当前该组为“语义融合扩大旋转”，样本标准差为 1.33 个百分点。普通推理单次最高 89.57%。这是划分内验证结果，不能代替未知比赛的检出率、品牌正确率或曝光计时误差。详见 docs/soccernet-ablation-results.md。

两段独立短片来自 Wikimedia Commons，作者 Mehr News Agency / Mehdi Mortazavian，按 CC BY 4.0 仅用于流程核查。德国对日本解码 1,151 帧，卡塔尔对厄瓜多尔 543 帧。缺少全场逐段人工真值。品牌先导检查只找到 4 个可信库内验证框，未知须保留。无可靠费率只列秒数，未经真实合同确认的金额标为情景估值。

## 合同验收演示

1. 以合同与播出版本建立任务。核对源摘要、采样规则、品牌库、模型和费率来源。记录断档及证据保存上限。

2. 在原画与分析叠图对照定位。标志置信度、图库相似分与人工确认分别留痕。修正区间必须注明操作者与理由，重新计算并保留旧值。

3. 出具人核对限制，按修订号冻结合同、事实、证据索引和指纹。双方分别确认或附理由退回。有争议时先处理，实质修改后另发新版。

4. 在离线副本检查文件清单与摘要，在原库检查是否为当前版本。双方意见、合同目标是否达到和证据是否完整是三个独立判断。软件无法证明自然人身份或公司授权，正式签章凭据由双方另行保管。

本机接口授权、外部汇总排序与模型分析草稿分别开关，默认都关闭。外部服务只接收用户批准的五项汇总事实。模型分析另存为待核对文本，不进入正式核验包。出具方与甲乙双方使用各自的独立凭据，缺少配置时只可保存草稿。

## 工程任务

### 注册与加载

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 组件名和入口登记 | 已完成 | P0 | 注册键唯一，错误键与重复键必须报错 | common/registry.py | tests/common/test_registry.py |
| R02 | 自动发现与导入回滚 | 已完成 | P0 | 失败模块不残留半注册组件，其他插件仍可用 | common/registry.py | tests/common/test_registry.py |
| R03 | 参数签名与类型校验 | 已完成 | P0 | 关键字、必填项、默认值和非法值在执行前校验 | common/registry.py | tests/data/test_registry_cmd.py |
| R04 | 可选依赖探测 | 已完成 | P0 | 无训练依赖可列出表，失败能力说明所缺依赖 | cli/registry_cmd.py | pitchside registry doctor |
| R05 | 十表和配方联检 | 已完成 | P0 | 两个固定数据配置均通过检查，缺乏加速依赖明示 | cli/registry_cmd.py | pitchside registry check football-board-sn |
| R06 | 模型卡和任务约束 | 已完成 | P0 | 权重、类别顺序、任务及输入尺寸匹配，模拟和真实分开 | models/card.py | tests/football/test_inference.py |
| R07 | 模型目录索引与别名 | 已完成 | P0 | 按运行定位模型，别名只指向可信归档，本轮不改生产别名 | models/catalog.py | tests/models |
| R08 | 校准包与离线回读 | 已完成 | P0 | 校验权重、清单、阈值和选模来源，路径空格不改变加载位置 | football/bundle.py | 499aad3、bc35873 |
| R09 | 视频内存帧推理 | 已完成 | P0 | Pillow RGB 帧无需写入中间图片，分割与四角输出均保留 | football/inference.py | 55ad51a |
| R10 | 冻结包完整回放 | 待实测 | P0 | 以验证集逐像素和逐角点核对 CPU、GPU，记录偏差和耗时 | football/bench.py | 冻结模型与设备 |

### 数据工程

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| D01 | 来源及使用范围记录 | 已完成 | P0 | 分割与标志来源、许可边界与原始比例分别记录 | scripts/import_soccernet.py | docs/football.md |
| D02 | 比赛分组与冻结清单 | 已完成 | P0 | 标志按场 4/2/2，分割保留官方划分，明确比赛编号缺失 | data/split | scripts/import_exposure.py |
| D03 | 数据版本深度核验 | 已完成 | P0 | 按任务和几何计算指纹，训练副本修改不影响原件 | data/pipeline.py | f0ada83eb26d、2f4c5d36ca44 |
| D04 | 数据分布和质检报告 | 已完成 | P0 | 每版报告能由样本、问题与处置快照重建 | data/validate | docs/adr/0036-experiment-evidence.md |
| D05 | 空场和负样本 | 已完成 | P0 | 独立 8 张补充无栏图，完成一次性误报评估并说明样本限制 | scripts/evaluate_board_negatives.py | 无栏 8 张中 7 张有误报，详见 docs/football-acceptance-run.md |
| D06 | 独立真实比赛录像 | 部分完成 | P0 | 两段短视频逐帧检查时间戳，另需跨整场、跨台标注 | football/media.py | [逐帧时间核对](football-file-timing.md)已覆盖 44,059 帧剪辑，仍缺完整比赛 |
| D07 | 人工曝光发生表 | 部分完成 | P0 | 双人标注起止时间、广告位、遮挡和品牌，保留仲裁记录 | docs/football-event-pilot.md | 两份不同录像的辅助草稿，缺双人独立标注及仲裁 |
| D08 | 格式转换与主动质检 | 已完成 | P1 | 保留标注人、类别几何、跨划分近似重复和处理前后计数 | data/convert | 4d11f0b、2576341、c86c30c · 组件验收，实标见指南表 |

### 实验与模型

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| M01 | 锁定实验输入 | 已完成 | P0 | 预检四段配方、版本、预训练权重摘要和环境 | train | scripts/verify_training.py |
| M02 | 训练追踪 | 已完成 | P0 | 逐轮回读 MLflow、归档文件、版本标签与权重 | train/tracking.py | scripts/verify_training.py |
| M03 | 实例分割基线 | 已完成 | P0 | 固定三种子，报告原图并集指标、阈值与遗漏帧 | eval/board_masks.py | docs/soccernet-ablation-results.md |
| M04 | 稠密解码和四相位实验 | 已完成 | P0 | 成对比较面积、背景、边界和短片段损失，保留失败组 | models/board_union.py | b2c6aae |
| M05 | 高分辨率对照 | 已完成 | P0 | 1536 输入重复三个种子，报告均值和波动 | models/board_context.py | b0a55d6、865e965、a1f2480 |
| M06 | 旋转与冻结语义 | 已完成 | P0 | 按预登记完成融合、轻量和全高清对照，合计 20 组 60 次 | docs/football-context.md | 78b4f04 · 60 份训练及验证引用齐全 |
| M07 | 标志旋转框训练 | 已完成 | P0 | 固定 11 组 33 次，按比赛复核召回与真实四边形 AP | eval/logo_obb.py | docs/exposure-results.md · 33 份验证归档及选模回读 |
| M08 | 阈值专项评估器 | 已完成 | P0 | 输出原图掩膜 IoU、四角点 AP 和逐图归档，测试禁调参 | eval | scripts/verify_football_eval.py |
| M09 | 选模及镜像核查 | 已完成 | P0 | 先冻结候选和规则，再对照镜像推理，记录引用 | scripts/select_football.py | docs/soccernet-choice.json · 三种子配对后保留普通推理 |
| M10 | 一次性正式测试 | 已完成 | P0 | 模型、参数和划分冻结后执行，禁按结果调参再测 | scripts/preflight_football.py | 3c0c781 · 两项正式测试与补充无栏测试均已计次、复核 |
| M11 | 统一设备测速 | 部分完成 | P0 | 记录冷启动、预热、P50、P95、显存、解码与写盘 | scripts/benchmark_football.py | docs/football-bench.md · 两个入选模型已测速，冷启动和写盘待测 |
| M12 | 真实品牌小样本检索 | 部分完成 | P1 | 训练支持集和参考图库分开，单品牌少量样本不外推 | football/brand_gallery.py | 38a458b |

### 视频处理

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| V01 | 本地容器校验 | 已完成 | P0 | 拒绝无效影片和外部索引，支持 MP4、MOV、AVI、WebM、MKV | football/media.py | 2cab7a3 |
| V02 | 时间戳与尾帧处理 | 已完成 | P0 | 源时间单调，末帧估计单独标注，容器帧数不作事实 | football/plugins/media_sampler.py | tests/football/test_media.py |
| V03 | 切镜与缺口分段 | 已完成 | P0 | 跨缺口不补时，保留重连次数和缺失毫秒 | football/plugins/media_sampler.py | 2cab7a3 |
| V04 | 授权流重连 | 已完成 | P0 | 限预登记地址，打开超时、重连、手动停止和异常结束实测 | football/media.py | docs/football-stream-timing.md · 本机 HTTP 合成流，超时、重连、手动停止已验 |
| V05 | 连续帧推理 | 已完成 | P0 | 一次加载校准模型，输出所有抽样帧和真实处理时延 | football/analysis.py | da03583 · 合成画面实测 |
| V06 | 栏面切片与回映 | 已完成 | P0 | 连通域长边切片、交叠、四角坐标回映与透视校正 | football/plugins/board_logos.py | 2de80dd · [原图对照](football-tile-study.md)、[录像复核](football-tile-audit.md)和[三种子补检](football-board-vote.md)，保留默认窗口，支持[后端和桌面补检复核](football-vote-review.md)，未确认不计时 |
| V07 | 区域筛选与去重 | 已完成 | P0 | 保留遮挡孔、跨片去重索引、低覆盖和边缘截断原因 | football/plugins/board_logos.py | tests/football/test_board_logos.py |
| V08 | 品牌图库核验 | 已完成 | P0 | 核验来源、图像指纹、重复和排除列表，空库不加载网络 | football/brand_gallery.py | 38a458b |
| V09 | 未知及并列拒识 | 已完成 | P0 | 首选分数、分差与可选颜色冲突检查，保留未知复核 | football/plugins/brand_dino.py | tests/football/test_brand_dino.py |
| V10 | 品牌计时前的准确性 | 部分完成 | P0 | 多场已知与库外真值独立校准，未达目标保持未知 | docs/football-brand-calibration.md | [4K 远景与图形回归](football-distance.md)消除栏外 Adidas 误提示，模糊 FIFA 仍误提示 Visa，独立 18 点覆盖维持 16 点，尚未校准 |
| V11 | 短轨迹及事件匹配 | 已完成 | P1 | 同镜头邻帧关联，按品牌一对一匹配并统计频次误差 | football/tracks.py | b9886df |
| V12 | 证据图片索引 | 已完成 | P0 | 绑定源时间、原图、叠图、掩膜和摘要，限制磁盘用量 | football/analysis.py | da03583 · 合成图片与预算 |

### 核算与复核

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| Q01 | 同品牌并集 | 已完成 | P0 | 12 至 16 秒与 14 至 18 秒重叠，结果 6 秒、1 次 | football/exposure.py | 59f0abc |
| Q02 | 质量分量 | 已完成 | P0 | 按可见交面积、质心、可见内部梯度和同屏干扰留依据 | football/plugins/visibility_quality.py | 2067c65 |
| Q03 | 等效时长 | 已完成 | P0 | 同屏取完整质量最高者，20 秒乘 0.4 加 10 秒乘 0.8 得 16 秒 | football/exposure.py | 59f0abc |
| Q04 | 分时费率结算 | 已完成 | P0 | 按边界分段，仅最终金额舍入。无价、币种冲突、部分覆盖不出总额 | football/exposure.py | tests/football/test_exposure.py |
| Q05 | 区别未知和排除 | 已完成 | P0 | 无栏、空栏、未知、低质量和短时段分别列出 | football/exposure.py | 59f0abc |
| Q06 | 区间修正与重算 | 已完成 | P0 | 审核人和理由必填，记录前后值，拒绝越界和重叠修正 | football/exposure.py | 59f0abc |
| Q07 | 规则敏感性与计时误差 | 部分完成 | P0 | 真实起止真值比较时长、频次，说明不同采样率与质量参数影响 | docs/football-event-pilot.md | 两个窗口和两种最短时长，缺完整事件及多采样率对照 |
| Q08 | 回放与正片区分 | 待开发 | P1 | 人工圈定回放、插播、缺失区间，不自动重复结算 | football | 时间轴标记 |

### 持久化

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| S01 | 领域库迁移及关联 | 已完成 | P0 | 比赛、播出、任务、品牌、原始证据、版本、费率、审计外键一致 | apps/api/src/pitchside_api/football_store.py | 6a6a686 · 数据事务测试 |
| S02 | 任务状态机 | 已完成 | P0 | 排队、执行、结束、失败、取消，重启隔离未完任务 | apps/api/src/pitchside_api/football_store.py | 6a6a686 · 中断恢复测试 |
| S03 | 更新冲突与追溯 | 已完成 | P0 | 同一版本只能发布一次，失败回滚且不替换原始候选 | apps/api/src/pitchside_api/football_store.py | 6a6a686 · 修订冲突测试 |
| S04 | 隔离备份恢复 | 已完成 | P0 | 校验快照、外键与版本，拒绝覆盖，原视频和图片独立归档 | apps/api/src/pitchside_api/football_store.py | 6a6a686 · 仅数据库 |
| S05 | 媒体与报告全套备份 | 已完成 | P0 | 恢复后核对全部外部文件摘要和任务引用，缺证据需告警 | apps/api | 84155d4 · 合成录像导出、隔离恢复及缺件校验 |

### 本机服务

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| A01 | 本机 API 连接 | 已完成 | P0 | 限制本机端口，无重定向，超时和无模型状态可读 | apps/desktop/src/api.rs | docs/adr/0035-rust-desktop.md |
| A02 | 上传与受控流入口 | 已完成 | P0 | 大文件分块并查摘要，直播只提交源标识，图片为辅助 | apps/api | docs/football-jobs.md · 分块摘要和受控别名测试，真实流另验 |
| A03 | 有界视频任务队列 | 已完成 | P0 | 单卡串行，返回进度，停止流后生成报告，取消不发布完成态 | apps/api | apps/api/tests · 单工作线程串行、取消与停止出包测试 |
| A04 | 分析服务授权 | 已完成 | P0 | 主开关默认关。启用后校验 X-API-Key 三种权限，密钥不落盘 | apps/api/src/pitchside_api/football_services.py | d8fdfc1 · 本机服务组件 |
| A05 | 外部报告辅助 | 已完成 | P1 | 独立开关默认关且须逐次确认，只允许既有事实排序，失败回退 | apps/api/src/pitchside_api/football_services.py | 20f190d · 模拟 HTTPS |
| A06 | 契约生成与兼容 | 已完成 | P0 | 版本化请求响应，重建 OpenAPI，Rust 反序列化测试，保留通用类型兼容 | apps/api | e5dfe04 · 生成文件复核、Rust 反序列化及 Web 类型检查 |

### 合同验收

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| C01 | 合同条款快照 | 已完成 | P0 | 锁定播出版本、品牌、双方、有效或等效秒数、目标值与比较符 | apps/api/src/pitchside_api/football_acceptance.py | f796a06 · 66 项服务层测试 |
| C02 | 第三方发布 | 已完成 | P0 | 快照锁定视频和帧清单摘要、规则、指标、修订号与限制 | apps/api/src/pitchside_api/football_acceptance.py | f796a06 · 66 项服务层测试 |
| C03 | 争议登记 | 已完成 | P0 | 指向具体时间或候选，记录理由，未处理争议阻止确认 | apps/api/src/pitchside_api/football_acceptance.py | f796a06 · 66 项服务层测试 |
| C04 | 退回与重新出具 | 已完成 | P0 | 保留旧意见，变更后生成新摘要，旧确认不得跨版生效 | apps/api/src/pitchside_api/football_acceptance.py | f796a06 · 66 项服务层测试 |
| C05 | 甲乙双方独立确认 | 已完成 | P0 | 服务端分别核对甲乙凭据，拒绝同账号、同密钥和重复决定。缺少配置仅草稿 | apps/api/src/pitchside_api/football_acceptance.py | f796a06 · 66 项服务层测试 |
| C06 | 验收包核验 | 已完成 | P0 | 核对摘要、原库、当前性及决议，信息不足不得推断已达标 | apps/api/src/pitchside_api/football_acceptance.py | f796a06 · 66 项服务层测试 |
| C07 | 实际双方认可 | 待实测 | P0 | 真实条款、授权和验收标准由合同参与人核准，软件记录仅说明流程 | 实际合同 | 需获授权双方 |
| C08 | 交付包复查 | 待开发 | P1 | 从交付包定位争议时间码，对照当前版与历史版的结论和签认范围 | apps/desktop/src | 历史与过期版本测试 |
| C09 | 外部真实性边界 | 待实测 | P0 | 由双方独立确认授权和凭证保管。离线摘要只核对内容，需另留签章原件及保管记录 | docs/football-acceptance.md | 实际签章与保管主体 |

### 桌面端

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| U01 | Rust 启动与连接探测 | 已完成 | P0 | 后台请求，在线、无模型、离线与重试分开显示 | apps/desktop/src | 连接测试 |
| U02 | 专业核验工作台 | 开发中 | P0 | D 深色主题，素材区、监看区、属性区、多轨时间轴，支持缩放 | apps/desktop/src | 原型仅作设计参考 |
| U03 | 录像与直播入口 | 部分完成 | P0 | 文件选择和拖放、授权来源选择、任务进度、取消或结束出报告 | apps/desktop/src | intake.rs、overview.rs · 已接队列、取消及停止，真实流待验 |
| U04 | 同步对照监看 | 已完成 | P0 | 原片与结果同源定位，原画、叠图、掩膜和候选信息可切换 | apps/desktop/src | 真实录像 4 任务 48 个视图，复核德国对日本第 203 帧 |
| U05 | 多轨时间轴 | 部分完成 | P0 | 视频、栏面、品牌、待复核、争议和缺口对齐，支持缩放、定位和快捷键 | apps/desktop/src | review/transport.rs · 已接定位、缩放、未结争议轨及跳转，多轨真人操作待验 |
| U06 | 证据属性与复核 | 部分完成 | P0 | 选择候选、修改品牌或边界、输入理由、保存并查看重算差异 | apps/desktop/src | [桌面复核](football-distance.md) · 已接未处理区间和保存差异，真实录像通过 Rust 客户端两次重算，真人操作待验 |
| U07 | 合同与签认面板 | 部分完成 | P0 | 条款、版本摘要、双方状态、争议与退回动作按权限显示 | apps/desktop/src | contracts.rs · 已接签认与争议，真实双方操作待验 |
| U08 | 统计和导出 | 部分完成 | P0 | 查看可见时长和品牌时长，点明细定位，导出后显示保存路径 | apps/desktop/src | 真实 ZIP 下载及摘要核对通过，人工另存对话框待验 |
| U09 | 训练与模型详情 | 待开发 | P1 | 只选择可信模型，展示版本、阈值、设备与实验对照 | apps/desktop/src | M09 |
| U10 | 故障与隐私状态 | 部分完成 | P0 | 空任务、无模型、断流、空间不足、权限失败有明确下一步。本机令牌不持久化，模型密钥仅按用户指令加密保存 | apps/desktop/src | 29c4d04 · 已测失败与取消后的返回操作，系统级故障待实测 |
| U11 | 分区与操作偏好 | 部分完成 | P1 | 项目区、监视器、检查器和时间轴可调，能恢复布局，不保存凭据 | apps/desktop/src | 420a8c9 · 服务栏可调宽 |
| U12 | 时间码和播放控制 | 部分完成 | P0 | 按源时间播放、逐样本回退与前进、标记、入出点、循环、定位选区 | apps/desktop/src | review/transport.rs · 已接采样播放、选区、待核帧和断档定位，变帧率录像待验 |
| U13 | 证据分组过滤 | 待开发 | P1 | 按品牌、遮挡、置信度、状态和争议筛选，保留当前播出版本 | apps/desktop/src | 复核队列 |
| U14 | 工作区与快捷键 | 待开发 | P1 | 素材、核验、统计、交付各用专属布局。输入框打字时不触发操作 | apps/desktop/src | 快捷键图例及回归 |

### 交付与验证

| 编号 | 工作项 | 状态 | 级别 | 验收条件 | 代码或责任点 | 证据或依赖 |
| --- | --- | --- | --- | --- | --- | --- |
| E01 | 自动综合报告 | 已完成 | P0 | 处理结束后从同一份结果输出报告、CSV、JSON 和图片证据 | football/export.py | 四份报告、ZIP 逐文件和清单验证通过 |
| E02 | 独立校验证据包 | 已完成 | P0 | 离线发现丢失、篡改、异常路径和不一致版本，报告限制可读 | football/export.py | b95b875、fb16c27 · 离线核验测试 |
| E03 | 真实两段录像全流程 | 已完成 | P0 | 导入、完成、查看、下载和复查。无品牌时不出假金额 | apps/api | docs/football-acceptance-run.md · Rust 客户端上传、GUI 复核、下载并校验 |
| E04 | 受控网络流全流程 | 已完成 | P0 | 接入、断开、重连、停止、报告和缺口记录 | apps/api | 20261228-084336-e563 · 合成 HTTP 32 场景通过，早期单次异常未复现 |
| E05 | 全量质量检查 | 已完成 | P0 | Ruff、核心库、API、注册表、MLflow、Rust 和生成契约测试 | scripts | 本轮 Python 3707 通过、7 跳过，Rust 65 通过。Ruff、注册表、MLflow 冒烟、契约与 Web 检查通过 |
| E06 | 可移机安装和启动 | 部分完成 | P0 | 依赖、配置模板、启动脚本、无密钥说明、独立包一致性 | scripts | a8e8bdd · 已有 CPU、CUDA 启动及检查脚本，独立包移机待验 |
| E07 | 答辩资料 | 待开发 | P1 | 架构图、ER 图、主要实验、失败案例及第三方证据核验演示 | docs | 最终冻结版本 |
| E08 | 无品牌的真实短片 | 已完成 | P0 | 仅有分割模型时保留有效栏面事实，未执行的品牌阶段不得出现达标或零金额 | apps/api | 两段仅栏面实测，品牌与计费未评估 |
| E09 | 长片性能与资源 | 待实测 | P1 | 记录单位时间吞吐、峰值内存及文件体积，容量不足时提示缺少的证据 | apps/api | 长录像与磁盘限制 |

## 十张注册表与模型查验

组件名用于选择实现，模型卡绑定权重和数据版本，MLflow 保存训练过程。启动时只发现插件。按名称选取前检查签名、关键字参数及所需依赖。新模型须经来源核验，模拟模型不得参与真实选型；生产别名需额外授权。

| 表 | 符号 | 登记数 | 输入与输出 | 检查重点 | 位置 | 回归入口 | 依赖提示 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| readers | READERS | 8 | 源目录与缺标策略 → SourceData | 保留样本身份、类别、坐标与缺标状态。多份人工结果须指定有效版本 | src/pitchside_ads/data/convert/registry.py | tests/data/test_convert.py | 依赖探测通过 |
| writers | WRITERS | 5 | 标准样本 → 目标格式文件 | 读写往返核对类别、坐标和空标签。无法表达的几何须拒绝或显式说明损失 | src/pitchside_ads/data/convert/registry.py | tests/data/test_round_trip.py | 依赖探测通过 |
| splitters | SPLITTERS | 8 | 样本与划分配置 → 三份样本清单 | 整场分配，冻结清单不得暗改。核对原始划分及跨集比赛交集 | src/pitchside_ads/data/split/registry.py | tests/data/test_registry_cmd.py | 依赖探测通过 |
| checks | CHECKS | 10 | 样本集 → 质检发现与处理记录 | 收集模式保留多项问题、触发参数、跳过原因与处置前后计数 | src/pitchside_ads/data/validate/registry.py | tests/data/test_registry_cmd.py | 依赖探测通过 |
| trainers | TRAINERS | 5 | 固定版本、模型及配方 → 权重与逐轮指标 | 真实与模拟分开。版本、权重、任务不符即拒绝，原件不受训练修改影响 | src/pitchside_ads/train/registry.py | tests/train/test_trainers.py | 依赖探测通过 |
| predictors | PREDICTORS | 6 | 权重、类别及输入 → 预测器 | 校验形状及类别顺序，保留掩膜或四角点。缺少推理依赖须给出明确原因 | src/pitchside_ads/models/predictor.py | tests/models/test_predictors.py | tensorrt 缺 tensorrt |
| exporters | EXPORTERS | 2 | 模型卡与参数 → 可部署产物 | 检查支持任务和后端依赖。逐类、逐坐标的一致性与实机速度另行验收 | src/pitchside_ads/models/exporter.py | tests/models/test_exporter.py | onnx 缺 onnx、onnxslim。tensorrt 缺 tensorrt |
| sources | FRAME_SOURCES | 5 | 源配置 → 可停止的帧序列 | 区分文件、实时源及断流。足球任务另由 media-sampler 记录 PTS、缺口与切镜 | src/pitchside_ads/infer/frames.py | tests/infer/test_frames.py | 依赖探测通过 |
| outputs | OUTPUTS | 4 | 推理帧与目标配置 → 结果文件或显示输出 | 核对输出数量与停止时资源释放。足球验收包另由领域导出器生成 | src/pitchside_ads/infer/output.py | tests/infer/test_outputs.py | 依赖探测通过 |
| football | STAGES | 12 | 业务数据与规则 → 领域阶段结果 | 核对阶段输入、错误和边界，经注册表构造。阶段缺失时保留未执行状态 | src/pitchside_ads/football/registry.py | tests/football/test_framework.py | 依赖探测通过 |

共发现 65 个组件。可用 uv run --no-sync pitchside registry doctor 核对全部十张表，按表执行 uv run --no-sync pitchside registry list football 查看实际组件。用 uv run --no-sync pitchside registry check football-board-sn 和 football-logo-ee 验证两份数据配置。

| 注册表 | 实际组件名 |
| --- | --- |
| readers | coco、csv、dota、label_studio、labelme、soccernet_board、voc、yolo |
| writers | coco、csv、dota、voc、yolo |
| splitters | group、hash、kfold、match-scene、match-time、preset、random、stratified |
| checks | box-outliers、boxes、classes、coverage、duplicates、image-quality、labels、near-duplicates、readable、yaml_valid |
| trainers | board-context、board-refine、board-union、demo、ultralytics |
| predictors | board-context、board-union、demo、onnx、tensorrt、ultralytics |
| exporters | onnx、tensorrt |
| sources | camera、folder、image、rtsp、video |
| outputs | images、json、video、window |
| football | annotation-agreement、board-logos、brand-dino、brand-tracks、event-eval、exposure、frame-import、group-review、media-sampler、quad-agreement、report-export、visibility-quality |

## 指南 66 项逐项对照

按用户提供的课程毕设扩展指南原顺序整理。下表保留原名和足球场景验收标准，工作簿另附原验收条件、入口与检索键。未做的硬件项目保留原号，不计入已完成。

### D0 · 底层工具

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G01 | 运行结束发通知 | 待开发 | P1 | 任务完成与断流提示 | 写入本机通知中心，允许接入已授权通知渠道，失败仅记重试状态 | 后端任务终态 | common/run.py |
| G02 | 定时任务 | 待开发 | P2 | 赛事质检日报 | 按播出日期和版本去重，可显式补算漏日，默认不创建定时计划 | 任务历史 | apps/api |
| G03 | 硬件资源记录 | 部分完成 | P1 | 推理与训练资源曲线 | 保留显存、CPU、温度和采样间隔，测记录开销 | 可用传感器 | scripts/benchmark_football.py |

### D1 · 清理与回收

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G04 | 磁盘占用分析 | 开发中 | P1 | 素材与模型容量预算 | 按阶段统计占用，排除被别名、报告和争议引用的文件 | 引用索引 | reset/plan.py |
| G05 | 模型保留策略 | 开发中 | P1 | 模型与证据保留 | 按可比指纹保留优选模型，预览、转回收区并还原，禁止清掉签认依据 | 受保护引用 | reset/restore.py |

### D2 · 数据转换

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G06 | CSV 格式 | 已完成 | P1 | 表格标注互通 | 读写类别和矩形，明确像素端点与空标注，和 VOC 逐图对齐 | 4d11f0b · 合成样本 VOC 对照 | tests/data/test_football_formats.py |
| G07 | VisDrone、DOTA、MOT 格式 | 已完成 | P1 | 足球标志旋转框交换 | 优先 DOTA 八坐标及难例，保留来源，未支持的格式单列 | 4d11f0b · DOTA 四角往返 | tests/data/test_football_formats.py |
| G08 | 标注平台导出的 JSON | 已完成 | P1 | 标注平台交接 | 优先 Label Studio，保留标注员、时间与裁决，冲突不默选 | 4d11f0b · 多人裁决测试 | tests/data/test_football_formats.py |
| G09 | 视频抽帧导入 | 部分完成 | P0 | 录像抽帧入库 | 按 PTS、镜头变换和近似重复抽取，绑定比赛与原帧 | 2576341 · 合成降重已验，真实抽查待补 | docs/football-frame-audit.md |
| G10 | 多数据集合并 | 开发中 | P1 | 不同来源合并 | 保留来源和授权，统一类别映射，只合并同任务同几何记录 | 数据发布 | data/convert |
| G11 | 自动预标注 | 开发中 | P1 | 候选转预标注 | 导出掩膜和四角点待审，记录保留、修正和补标比例 | 候选模型 | football/inference.py |

### D3 · 划分与版本

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G12 | k 折交叉验证 | 部分完成 | P1 | 按比赛交叉验证 | 只在开发集上整场轮换，汇总各折，正式测试集保持封存 | c86c30c · 组互斥及合成汇总已验，真实每折待跑 | docs/football-match-reviews.md |
| G13 | 按时间划分 | 部分完成 | P1 | 按播出时间迁移验证 | 按比赛首播时刻划分，禁同场跨组，拒绝日期缺失 | c86c30c · 时间边界已验，缺完整比赛元数据 | docs/football-match-reviews.md |
| G14 | 按场景划分 | 部分完成 | P1 | 困难环境留出 | 按球门网、遮挡和远景分组，隔离整场并按子集评估 | c86c30c · 场景汇总已验，缺独立场景 AP | docs/football-match-reviews.md |
| G15 | 主动学习选图 | 开发中 | P1 | 优先复核不确定画面 | 综合临界分数、分差和镜头去重，在同预算下比较随机采样 | 待标池 | football |

### D4 · 数据质检

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G16 | 清晰度与亮度 | 部分完成 | P1 | 画质质检 | 测锐度、明度和过曝率，按昼夜人工抽查阈值 | 2576341 · 待按比赛人工抽查 | docs/football-frame-audit.md |
| G17 | 近似重复 | 部分完成 | P1 | 跨场近似重复 | 报跨划分相似对与处置前后变化，禁止静默删测试图 | 2576341 · 合成相似帧筛查已验 | docs/football-frame-audit.md |
| G18 | 异常框检测 | 部分完成 | P1 | 异常长条与标志框 | 仅用训练集拟合类内分布，报告疑似离群和复核命中率 | 2576341 · 待复核命中率 | docs/football-frame-audit.md |
| G19 | 标注一致性 | 部分完成 | P1 | 双人标注分歧 | 以掩膜或四角点重叠衡量一致性，输出未匹配及仲裁结果 | c86c30c · 双人匹配已验，缺实标员与仲裁 | docs/football-match-reviews.md |
| G20 | 用模型反查标注 | 开发中 | P1 | 反查漏标 | 以高置信度未配对目标生成人审清单，校正后发布新版本 | 复核权限 | eval |
| G21 | 数据分析与质检报告 | 部分完成 | P0 | 数据分布与质检报告 | 两套真实版本均留报告，补原始问题定位和可视化抽查 | 版本快照 | data/validate/report.py |

### D5 · 训练

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G22 | 多模型对比 | 部分完成 | P0 | 同条件模型比较 | 对齐划分、原图几何、设备与预热，列验证精度、时延、体积 | 专项评估 | docs/soccernet-ablation-results.md |
| G23 | 加一个非 YOLO 的基线 | 待开发 | P1 | 独立非 YOLO 基线 | 用同一验证掩膜评估独立结构，冻结特征融合单独计入消融 | 同划分同口径 | eval/board_masks.py |
| G24 | 改网络结构 | 部分完成 | P0 | 小面积栏面解码 | 比较稠密并集、四相位与冻结语义融合，附参数和速度 | 配对训练 | models/board_context.py |
| G25 | 改损失函数 | 已完成 | P0 | 边界与短片段加权 | 保持其他参数一致，列三种子和联合作用，公开无提升组 | b2c6aae | docs/soccernet-factorial.md |
| G26 | 超参数搜索 | 部分完成 | P1 | 受控超参数试验 | 固定候选、种子和验证阈值网格，确认选型后才看测试 | 预登记 | docs/football-ablation.md |
| G27 | 处理类别不均衡 | 部分完成 | P1 | 困难片段与背景不平衡 | 针对单类前景稀疏比较片段召回和背景误报，不宣称多类 AP | b2c6aae | docs/soccernet-factorial.md |
| G28 | 训练任务队列 | 部分完成 | P1 | 单卡训练队列 | 已有分步实验进程，补桌面提交、取消、重启恢复及显存释放 | 训练配方 | train |

### D6 · 评估

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G29 | 精度速度对比表 | 部分完成 | P0 | 速度与精度联合比较 | 统一预热、设备、精度和批量，不可比记录拒绝合表 | 入选模型实测 430 次均与归档一致，其余对照组待测 | scripts/benchmark_football.py |
| G30 | 多个随机种子 | 已完成 | P0 | 跨种子稳定性 | 每组 42、137、2026，列均值、样本标准差和配对差异 | b2c6aae | docs/soccernet-factorial.md |
| G31 | 分场景评估 | 已完成 | P0 | 球门网遮挡专项 | 分场景量化失误，依据短斜条漏检设计片段损失并复测 | b2c6aae | scripts/analyze_board_errors.py |
| G32 | 消融实验自动出表 | 已完成 | P0 | 消融表与可复算选模 | scripts/report_football_ablation.py --require-complete 核对组与种子并出表，可按清单重算选模 | 分割 60+3 份、标志 33 份验证归档通过完整性检查 | scripts/select_football.py |
| G33 | 事件级评估 | 部分完成 | P0 | 曝光事件核查 | 按品牌与片段时间交并比一对一匹配，和人工区间对照 | b9886df · 事件评估逻辑已有，独立人工真值待补 | football/tracks.py |
| G34 | 抗干扰测试 | 待开发 | P1 | 转播画质干扰 | 按亮度、噪声、模糊和压缩等级生成验证曲线，固定像素真值 | 冻结验证条件 | eval |
| G35 | PR 曲线和混淆矩阵图 | 部分完成 | P1 | 论文矢量图 | 导出真实阈值曲线、混淆矩阵、样本数及明细，不混用 AP 和 IoU | 验证归档 | scripts/plot_board_validation.py |

### D7 · 导出与加速

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G36 | 支持 YOLO26 的端到端输出 | 暂缓 | P2 | 新架构端到端输出 | 现用 YOLO11 与自定义分割头，待有兼容权重后验证新输出 | YOLO26 对照权重 | models |
| G37 | OpenVINO 后端 | 暂缓 | P2 | 无独显部署 | 先确保掩膜和角点完整，再做跨后端误差及 CPU 时延验证 | 兼容导出器 | models |
| G38 | INT8 量化 | 暂缓 | P2 | 定点推理 | 校准仅取训练样本，比较边缘像素、速度、大小和精度 | 兼容后端 | models |
| G39 | 剪枝或蒸馏 | 部分完成 | P2 | 轻量结构与知识迁移 | 预登记轻量结构。只有真实裁剪或蒸馏并量化参数变化才算原项 | 完整教师模型 | docs/football-light.md |
| G40 | 部署到边缘设备 | 暂缓 | P2 | 现场边缘设备 | 须实机核对帧率、功耗和几何一致性，当前仅本机开发 | 额外设备 | deploy |

### D8 · 推理

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G41 | 跟踪加事件 | 部分完成 | P0 | 跨帧品牌露出 | 已实现事件并集，补稳定轨迹、断流边界和人工对照 | 59f0abc | football/exposure.py |
| G42 | 换成更强的跟踪算法 | 待开发 | P2 | 品牌关联对照 | 与相邻帧四角 IoU 比较 ID 切换，未知品牌不自动继承 | 目标轨迹真值 | football/tracks.py |
| G43 | 过线计数 | 暂缓 | P2 | 过线规则的适用性 | 广告栏随镜头运动，不用过线数替代曝光。仅在合同有分区越线要求时实现 | 明确计数条款 | football |
| G44 | 多边形区域规则 | 待开发 | P1 | 合同约定有效区域 | 画面多边形划定排除区，测试边缘抖动，保存对应画面尺寸与版本 | 合同规则 | football |
| G45 | 结果美化 | 部分完成 | P0 | 商业核验叠图 | 原画、掩膜、框和不遮挡标签，附时间码、证据号与图例 | 55ad51a | football/single.py |
| G46 | 切图推理 | 部分完成 | P0 | 长条广告栏切片 | 已实现跨片回映、去重和裁正，补小标志真实召回与耗时 | 2de80dd | football/plugins/board_logos.py |
| G47 | 跳帧加速 | 部分完成 | P0 | 时间戳采样 | 比较 2、5、10 帧每秒的耗时与事件召回，断流不补时 | 已测本机合成 HTTP 源，真实直播待验 | football/media.py |
| G48 | 多路相机 | 待开发 | P1 | 同场多渠道分析 | 按来源隔离队列与时钟，统计并发吞吐，单路故障独立处理 | 资源限额 | apps/api |
| G49 | 语音播报 | 暂缓 | P2 | 异常语音通知 | 录制断开可选语音与冷却，默认无声，以时间轴标记为主 | 本机语音设备 | apps/desktop |
| G50 | 目标之间的关系 | 部分完成 | P0 | 标志归属广告栏 | 用原帧掩膜和四角连续相交面积筛选，另测人工归属正确率 | 2de80dd | football/plugins/board_logos.py |
| G51 | 测距与测速 | 不适用 | P2 | 像素与现实距离 | 合同记录画面可见面积与时长，缺相机标定不推算真实米数或速度 | 独立物理量任务 | 无 |

### D9 · 桌面端

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G52 | 点位管理与多画面 | 待开发 | P1 | 多播出版本监看 | 只允许登记流源，分别显示状态与断档，双击聚焦和返回 | 视频来源 | apps/desktop |
| G53 | 告警规则界面 | 部分完成 | P0 | 合同与计时规则 | 阈值、最短时长、区域及费率改动需预览重算，留存旧版 | 59f0abc、f796a06 · 已有规则和条款服务 | apps/desktop |
| G54 | 事件回放 | 部分完成 | P0 | 争议证据定位 | 按原帧时间码核验前后文，删除缓存不得影响不可变交付证据 | 媒体索引 | apps/desktop |
| G55 | 质检工位模式 | 待开发 | P1 | 逐项核验工作区 | 从候选列表进入复核，保存后跳下一项，记录单项操作耗时 | 待审状态 | apps/desktop |
| G56 | 扫码追溯与检测单 | 部分完成 | P0 | 验收单追溯 | 按合同号、任务号、版本与摘要反查证据，二维码只放短引用 | f796a06 · 支持版本快照与内容摘要回查 | apps/api |
| G57 | 声光报警器联动 | 不适用 | P2 | 物理报警器 | 软件用于第三方广告核验，没有工业声光设备控制需求 | 无外设场景 | 无 |

### D9 · Web 端

| 编号 | 指南原名 | 状态 | 级别 | 足球场景 | 预期验收 | 证据或依赖 | 实现位置 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G58 | 登录与角色权限 | 部分完成 | P0 | 本机角色与双方身份 | 后端校验只读、操作、管理权限，合同发布方与双方凭据独立 | 已接桌面权限与签认凭据，真实多方授权待验 | apps/api |
| G59 | 告警处置闭环 | 部分完成 | P0 | 误报与争议流转 | 按候选、提交者与理由登记，处置后重新发布，冲突拒绝覆盖 | contracts.rs · 争议操作已接，真实双方冲突待验 | apps/api |
| G60 | 统计大屏 | 部分完成 | P0 | 可下钻的统计分析 | 曝光趋势、品牌排行、缺口与待核查时长均能回到源帧 | 已测排行、待识别与断档后的采样定位，完整真实录像待验 | apps/desktop/src/desktop/overview/interaction.rs |
| G61 | 报表导出 | 部分完成 | P0 | 综合报告和验收附件 | 同源生成带图报告、逐段 CSV、JSON 与证据校验清单 | b95b875、fb16c27 · PDF、明细、清单与 ZIP | football/export.py |
| G62 | 训练控制台 | 待开发 | P1 | 桌面实验管理 | 选固定版本和配方、预检、排队、对比，模拟结果隔离 | 训练队列 | apps/desktop |
| G63 | 大模型巡检报告 | 部分完成 | P1 | 大模型辅助摘要 | 正式包仅允许外部排序。独立草稿须确认本次发送，失败回退本机摘要 | e5dfe04 · 桌面端加密配置与模拟调用已验，真实服务待验 | docs/football-services.md |
| G64 | 智能体助手 | 待开发 | P2 | 本地自然语言查询 | 白名单查询任务、缺口和标注依据。变更只转到人工确认页 | 角色权限 | apps/api |
| G65 | 误报回流再训练 | 开发中 | P1 | 误报回流 | 人工复核后进入隔离待标池，保留授权与比赛组，重训对照同类误报 | 新数据版本 | data |
| G66 | 知识库问答 | 待开发 | P1 | 合同及规则检索 | 返回条款页码或规则版本与原文片段，无匹配时拒绝推断 | 本机知识库 | apps/api |

详细业务模块与答辩设计见 [项目设计目标](football-project-scope.md)。

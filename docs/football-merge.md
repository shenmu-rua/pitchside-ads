# 多来源比赛数据合并

## 验收和范围

手工拼接目录可能覆盖同名帧、拆开同场比赛，或把不同名字的同一类别分开。验收要求每类目标数严格等于各来源经过映射后的计数之和，每个样本能追溯来源版本、许可记录、原身份、比赛与播出版本。重复像素、同场跨分区、未映射类别和保留划分被改写均须报错。合成测试只检验流程。

## 组织原始输入

在新目录下为每份来源建一个与 id 同名的子目录。来源用平台已支持的标注格式，样本身份为 `当地比赛名/机位/帧.jpg` 或 `train/当地比赛名/帧.jpg`。首层若有历史分区必须与登记一致。目录根只保留来源目录与 `merge.json`。合并登记示例如下。

```json
{
  "schema": "football-merge-v1",
  "classes": ["board"],
  "matches": {"cup-a":"train", "cup-b":"val", "cup-c":"test"},
  "sources": [
    {"id":"north","version":"2026-10","rights":"permit-31","format":"csv",
     "classes":{"ad":"board"},
     "games":{"local-01":{"match":"cup-a","broadcast":"feed-n"},
              "local-02":{"match":"cup-b","broadcast":"feed-n"}}},
    {"id":"south","version":"r2","rights":"permit-34","format":"dota",
     "classes":{"sign":"board"},
     "games":{"final":{"match":"cup-c","broadcast":"feed-s"}}}
  ]
}
```

比赛表为各来源共用，同一比赛的集锦、回放、裁剪和不同播出版本应指向同一 match。用独立且授权的数据准备登记，不能凭改目录名识别真实归属。许可与权属须人工核实。缺失标注保持 unlabeled，只有显式空标注为 no_objects。保留原标志四角、轮廓、关键点及难例字段。

## 操作

```powershell
uv run --no-sync python -m pitchside_ads.cli.football_merge data/raw/cup --audit runs/cup-merge-01.json
```

数据集配置选择 `source.format: football_merge`、`source.missing_label: unlabeled`、`split.method: preset`，类别与合并表一致。使用常规 `pitchside data check`、`prepare`、`verify --deep`、`report` 发布和复核版本，追加 `--split <已发布版本的 split.json>` 并换用新审计路径，核对全部样本身份和分区。合并清单不允许任意删样重分。若质检需要清洗，应在新来源版本上显式处理并重新审计。未核对前不能据此训练。

输出身份保留分区、比赛、来源和来源内身份。审计记录包含登记指纹、各来源原始内容指纹、全量样本指纹、各类计数和逐帧映射。相同图像即便重新命名或无损改封装也拒绝合并，先由人工裁决再建立新输入。此处按显示方向 RGB 像素核对精确重复，缩放和有损重编码还需平台 `near_duplicates` 检查及人工复核。只写入新审计文件，原始目录保持只读。

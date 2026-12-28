"""版本只读的两份数据报告，统计不依赖图像解码或训练框架。"""

from collections import Counter

from pitchside_ads.common.fileio import atomic_write_text, read_json, write_json
from pitchside_ads.common.run import Run
from pitchside_ads.data.core.model import PARTS, Sample
from pitchside_ads.data.core.version import DatasetVersion, VersionCheckError, verify_version


def distribution(samples: list[Sample], classes: list[str]) -> dict:
    """以原图外接框像素面积分档，位置为归一化中心点的 5×5 网格。"""
    labels = Counter({name: 0 for name in classes})
    sizes = Counter(small=0, medium=0, large=0)
    positions = [[0] * 5 for _ in range(5)]
    for sample in samples:
        for obj in sample.objects:
            labels[obj.cls] += 1
            box = obj.box
            area = box.width * box.height
            sizes["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
            col = int((box.x1 + box.x2) * 2.5 / sample.width)
            row = int((box.y1 + box.y2) * 2.5 / sample.height)
            positions[max(0, min(row, 4))][max(0, min(col, 4))] += 1
    return {
        "images": len(samples),
        "objects": sum(labels.values()),
        "classes": dict(labels),
        "status": dict(Counter(s.status for s in samples)),
        "resolutions": dict(Counter(f"{s.width}x{s.height}" for s in samples)),
        "objects_per_image": dict(
            Counter(str(len(s.objects)) for s in samples if s.status != "unlabeled")
        ),
        "box_area_px": dict(sizes),
        "centers_5x5": positions,
    }


def _items(values: dict) -> str:
    return "、".join(f"{key} {value}" for key, value in values.items()) or "无"


def generate_reports(version: DatasetVersion, run: Run) -> None:
    problems = verify_version(version)
    if problems:
        raise VersionCheckError("；".join(problems))
    info = version.info
    ref = f"{version.dataset}@{version.version}"
    run.add_input("dataset", ref)
    run.add_input("data_run", info.get("created_by", ""))
    run.add_input("dataset_fp", info["fingerprints"]["dataset"])
    run.add_input("split_fp", info["fingerprints"]["split"])
    samples = version.samples()
    split = version.split()
    classes = info["settings"]["classes"]
    if set(split.assignment) != {s.id for s in samples}:
        raise VersionCheckError("样本和划分清单不一致")
    stats = {"all": distribution(samples, classes)}
    for part in PARTS:
        stats[part] = distribution([s for s in samples if split.assignment[s.id] == part], classes)
    write_json(
        run.path("distribution.json"),
        {
            "dataset": ref,
            "split_fp": run.info["inputs"]["split_fp"],
            "parts": stats,
            "area_ranges": "horizontal box pixels: small < 1024, medium [1024,9216), large >= 9216",
        },
    )
    lines = [
        f"# 数据分布 · {ref}",
        "",
        "| 划分 | 图片 | 目标 | 小 | 中 | 大 | 各类数量 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for part, item in stats.items():
        sizes = item["box_area_px"]
        labels = "、".join(f"{k} {v}" for k, v in item["classes"].items())
        lines.append(
            f"| {part} | {item['images']} | {item['objects']} | {sizes['small']} | {sizes['medium']} | {sizes['large']} | {labels} |"
        )
    lines.extend(
        [
            "",
            "按外接框面积分档，小于 32² 像素为小，达到 96² 为大。中心位置按原图从左上到右下计数。未标注图片不计入每图目标数分布。",
            "",
        ]
    )
    for part, item in stats.items():
        lines.extend(
            [
                f"## {part}",
                "",
                f"- 分辨率及图片数　{_items(item['resolutions'])}",
                f"- 每图目标数及图片数　{_items(item['objects_per_image'])}",
                f"- 标注状态　{_items(item['status'])}",
                "",
                "```",
                *(" ".join(map(str, row)) for row in item["centers_5x5"]),
                "```",
                "",
            ]
        )
    atomic_write_text(run.path("distribution.md"), "\n".join(lines))
    # 历史版本的质检运行可能已被清理，不能将缺失的明细解释成零问题。
    detail = info.get("quality", {})
    if "quality" in info["fingerprints"]:
        detail = read_json(version.path / "quality.json")
    counts = Counter(issue["check"] for issue in detail.get("issues", []))
    write_json(
        run.path("quality.json"), {"dataset": ref, "by_check": dict(counts), "detail": detail}
    )
    audit = detail.get("audit")
    lines = [
        f"# 数据质检 · {ref}",
        f"质检汇总　{_items(detail['summary']) if 'summary' in detail else '不可用'}",
        f"跳过的检查　{_items(detail['skipped']) if 'skipped' in detail else '不可用'}",
    ]
    if audit:
        lines.extend(
            [
                "| 阶段 | 图片 | 目标 |\n|---|---:|---:|\n"
                f"| 处理前 | {audit['before']['images']} | {audit['before']['objects']} |\n"
                f"| 发布后 | {audit['after']['images']} | {audit['after']['objects']} |",
                f"清洗动作 {len(audit['actions'])} 项，额外剔除背景图 {audit['background_removed']} 张。",
                f"按检查项统计问题数　{_items(counts)}",
                "具体问题与实际执行的动作分别见 quality.json 的 detail.issues 和 detail.audit.actions。",
            ]
        )
    else:
        lines.append("历史版本未保存可核对的处置明细，仅显示可用摘要。")
    atomic_write_text(run.path("quality.md"), "\n\n".join(lines) + "\n")
    run.summary.update(
        images=len(samples), objects=stats["all"]["objects"], quality_detail=bool(audit)
    )

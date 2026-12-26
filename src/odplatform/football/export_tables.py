"""核验包的报告和明细表。文案只从已核对的本地数值生成。"""

from __future__ import annotations

import csv
import html
import json
import re
import unicodedata
from io import StringIO
from pathlib import Path

from odplatform.common.fileio import atomic_write_text
from odplatform.football.export_verify import IMAGES, TABLES

COLUMNS = {
    "frames": "frame_index evidence_ref start_ms end_ms cut_id source_ms gap_before_ms end_estimated width height board_pixels area_ratio original original_sha256 overlay overlay_sha256 mask mask_sha256 logos tracks tiles ignored_components skipped_tiles",
    "brands": "brand_id count duration_ms equivalent_ms kind currency amount priced_ms",
    "intervals": "state brand_id cut_id start_ms end_ms duration_ms equivalent_ms evidence_refs",
    "segments": "state brand_id cut_id interval_start_ms start_ms end_ms candidate_id candidate_ids asset_id evidence_ref quality quality_fraction area position clarity clutter",
    "charges": "brand_id candidate_id evidence_ref start_ms end_ms rate_index",
    "evidence": "id evidence_ref cut_id start_ms end_ms brand_id asset_id score area_ratio position clarity",
    "reviews": "candidate_id evidence_ref start_ms end_ms before after brand_id asset_id exclude operator reason",
    "rates": "rate_index start_ms end_ms reference_ms price currency scenario source",
    "exceptions": "status candidate_id brand_id asset_id start_ms end_ms cut_id evidence_ref reasons",
    "audit": "seq job_id at action revision operator reason",
    "limitations": "note",
    "decisions": "revision version sha256 actor role decision reason at",
}

STATUS = {"pending": "待签认", "returned": "已退回", "accepted": "已签认", "disputed": "有争议"}
VALUES = {
    "none": "未提供有效费率",
    "partial": "费率覆盖不全",
    "mixed": "费率口径混合",
    "reference": "参考估值",
    "scenario": "情景估值",
}
LABELS = {
    "observed_ms": "观察时长",
    "board_visible_ms": "广告栏可见时长",
    "known_ms": "确认品牌覆盖时长",
    "unknown_ms": "未知品牌覆盖时长",
    "brand_count": "确认品牌数",
}


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, str):
        # 拒绝由空格、控制符、全角字符和不可见格式符伪装的表格公式。
        text = unicodedata.normalize("NFKC", value)
        first = next((c for c in text if not c.isspace() and unicodedata.category(c) != "Cf"), "")
        if first in {"=", "+", "-", "@"} or value.startswith(("\r", "\t", "\n")):
            return "'" + value
    return value


def _tables(facts):
    report = facts["report"]
    tables = {name: [] for name in TABLES}
    for frame in facts["frames"]:
        row = {**frame, "evidence_ref": f"frame:{frame['frame_index']}"}
        if not facts["time_applicable"]:
            for name in (
                "start_ms",
                "end_ms",
                "source_ms",
                "gap_before_ms",
                "end_estimated",
                "cut_id",
            ):
                row[name] = None
        tables["frames"].append(row)
    tables["audit"] = facts["audit"]
    tables["decisions"] = (facts["acceptance"] or {}).get("decisions", [])
    tables["limitations"] = [{"note": v} for v in facts["summary"]["limitations"]]
    for i, rate in enumerate(report["rates"]):
        tables["rates"].append({**rate, "rate_index": i})
    tables["evidence"] = report["evidence"].values()
    for item in report["reviews"]:
        ref = report["evidence"][item["candidate_id"]]["evidence_ref"]
        tables["reviews"].append({**item, "evidence_ref": ref})
    tables["exceptions"] = [*report["unknown"], *report["filtered"]]
    for brand in report["brands"]:
        tables["brands"].append({**brand, **brand["valuation"]})
        for interval in brand["intervals"]:
            tables["intervals"].append({**interval, "state": "confirmed"})
    for interval in report["short"]:
        tables["intervals"].append({**interval, "state": "short"})
    for interval in tables["intervals"]:
        for seg in interval["segments"]:
            common = {
                "brand_id": interval["brand_id"],
                "candidate_id": seg["candidate_id"],
                "evidence_ref": seg["evidence_ref"],
            }
            tables["segments"].append(
                {
                    **common,
                    **seg,
                    **seg["weights"],
                    "state": interval["state"],
                    "cut_id": interval["cut_id"],
                    "interval_start_ms": interval["start_ms"],
                }
            )
            tables["charges"].extend({**common, **charge} for charge in seg["charges"])
    return tables


def _esc(value) -> str:
    clean = " ".join(str(value).split()) if value is not None else ""
    if not clean:
        return "未记录"
    return re.sub(r"([\\|*_\x60\[\]{}()!#~])", r"\\\1", html.escape(clean, quote=False))


def status_text(facts) -> str:
    record = facts["acceptance"]
    if not record:
        return "未附签认记录"
    return f"{STATUS[record['status']]} · 第 {record['version']} 版"


def value_text(brand) -> str:
    state = brand["valuation"]
    kind = VALUES[state["kind"]]
    return kind if state["amount"] is None else f"{kind} {state['amount']} {state['currency']}"


def metrics(facts) -> list[tuple[str, str]]:
    report = facts["report"]
    if not facts["time_applicable"]:
        row = facts["frames"][0]
        return [
            ("图像尺寸", f"{row['width']} × {row['height']}"),
            ("栏面像素", str(row["board_pixels"])),
            ("栏面占比", f"{row['area_ratio']:.2%}"),
            ("曝光时长与估值", "不适用"),
        ]
    return [
        (
            LABELS[key],
            str(len(report["brands"])) if key == "brand_count" else f"{report[key] / 1000:.3f} 秒",
        )
        for key in facts["assist"]["order"]
    ]


def sample_frames(facts):
    """优先展示确认、未知及其他区域。只挑选实际留图的帧。"""
    rows = {
        f"frame:{row['frame_index']}": row for row in facts["frames"] if any(row[k] for k in IMAGES)
    }
    report = facts["report"]
    selected = []
    for refs in (
        (
            ref
            for brand in report["brands"]
            for interval in brand["intervals"]
            for ref in interval["evidence_refs"]
        ),
        (item["evidence_ref"] for item in report["unknown"]),
        iter(rows),
    ):
        for ref in refs:
            if ref in rows and ref not in selected:
                selected.append(ref)
                break
    return [rows[ref] for ref in selected]


def _markdown(facts) -> str:
    report, job, summary = facts["report"], facts["job"], facts["summary"]
    image = not facts["time_applicable"]
    media = summary["media"]
    title = "单图空间核验" if image else "转播曝光核验"
    lines = [
        f"# 足球场边广告 · {title}报告",
        "",
        f"**{_esc(job['match_name'])}**　{_esc(job['title'])}",
        "",
        f"任务 {_esc(job['id'])}　播出版本 {_esc(job['video_id'])}　报告修订 {job['revision']}　{status_text(facts)}",
        "",
        "## 核验结论",
        "",
        "| 项目 | 核验结果 |",
        "| --- | ---: |",
        *(f"| {k} | {v} |" for k, v in metrics(facts)),
        "",
    ]
    if image:
        lines += [
            "单图只描述当前画面的可见广告栏与候选。没有时间轴，不计时、不计价。原始空报告中的计时占位值只供核对摘要。",
            "",
        ]
    else:
        lines += [
            f"观察 {len(facts['frames'])} 帧区间，时间基准为 {_esc(media.get('time_base'))}。"
            f"末端按估算处理的区间有 {sum(row['end_estimated'] for row in facts['frames'])} 个，"
            f"空栏时长为 {report['empty_board_ms'] / 1000:.3f} 秒。",
            "",
            "区间包含起点，排除终点。同品牌同屏取质量最高的候选；相同品牌只按时间并集计时。"
            "切镜及空档不自动补时。已确认和未知品牌可能同屏，不可将两者相加作为总时长。",
            "",
            "## 品牌曝光与估值",
            "",
        ]
        if report["brands"]:
            lines += [
                "| 品牌 | 区间数 | 露出秒数 | 等效秒数 | 估值口径及金额 |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
            for b in report["brands"]:
                lines.append(
                    f"| {_esc(b['brand_id'])} | {b['count']} | {b['duration_ms'] / 1000:.3f} | {b['equivalent_ms'] / 1000:.3f} | {_esc(value_text(b))} |"
                )
            lines += [""]
        else:
            lines += ["没有达到当前规则的确认品牌。该结果不能用于断言画面没有品牌。", ""]
        lines += [
            "等效时长按分段时长乘以面积、位置、清晰度和同屏干扰权重后求和。"
            "情景估值使用假设费率。无费率、覆盖不全或来源混合时不列总额。未列金额不能解读为零。",
            "",
            f"原始候选 {len(report['evidence'])} 条，未知分段 {len(report['unknown'])} 条，"
            f"规则过滤 {len(report['filtered'])} 条，未达最低时长 {len(report['short'])} 段，"
            f"复核记录 {len(report['reviews'])} 条。",
            "",
        ]
        if facts["assist"]["mode"] == "external":
            lines += ["本次使用外部服务排列摘要项目，全部数值和说明来自本地报告。", ""]
    kept = sum(any(f[k] for k in IMAGES) for f in facts["frames"])
    lines += [
        "## 证据与复核",
        "",
        f"在 {len(facts['frames'])} 条观察中，{kept} 条留有图片。其余记录仅保留数据索引，未补造截图。",
        "",
        "从 [品牌区间](csv/intervals.csv) 和 [质量分段](csv/segments.csv) 查找候选编号，"
        "再用 [原始候选](csv/evidence.csv) 中的帧引用定位 [图片和时间](csv/frames.csv)。"
        "复核前后值见 [复核明细](csv/reviews.csv)，费率与计价范围见 [费率表](csv/rates.csv) 和 [计价分段](csv/charges.csv)。",
        "",
    ]
    for row in sample_frames(facts):
        span = "" if image else f"　[{row['start_ms']}, {row['end_ms']}) 毫秒"
        links = " · ".join(
            f"[{label}]({row[k]})"
            for k, label in zip(IMAGES, ("原图", "叠加图", "掩膜"), strict=True)
            if row[k]
        )
        path = row["overlay"] or row["original"] or row["mask"]
        lines += [
            f"### 帧 {row['frame_index']}{span}",
            "",
            links,
            "",
            f"![证据帧 {row['frame_index']}]({path})",
            "",
        ]
    lines += [
        "## 规则、限制和签认",
        "",
        f"使用规则 {_esc(report['rules']['version'])}。阶段记录如下。",
        "",
    ]
    lines.extend(f"- {_esc(k)}　{_esc(v)}" for k, v in sorted(summary["stages"].items()))
    if not summary["stages"]:
        lines.append("- 未记录阶段版本。")
    lines += ["", "### 适用限制", ""]
    lines.extend(
        f"- {_esc(note)}"
        for note in summary["limitations"]
        or ["未提供专项限制说明，需结合素材来源和模型适用性复核。"]
    )
    lines += ["", f"**报告验收**　{status_text(facts)}", ""]
    record = facts["acceptance"]
    if record:
        lines += [f"签认快照 SHA-256　{record['sha256']}", ""]
        for row in record["decisions"]:
            lines += [
                f"- {_esc(row['at'])}　{_esc(row['actor'])}　{_esc(row['role'])}　{_esc(row['decision'])}　{_esc(row.get('reason'))}"
            ]
        lines += [""]
    lines += [
        "**素材使用授权**　签认只针对所列业务报告。视频、截图和商标的使用与再分发权限须单独核实。",
        "",
        "## 独立核对",
        "",
        f"- 来源 SHA-256　{_esc(summary.get('source_sha256'))}",
        f"- 帧清单 SHA-256　{summary['frames_sha256']}",
        f"- 当前报告 SHA-256　{facts['report_sha256']}",
        f"- 规则指纹　{_esc(report['rules_fp'])}",
        f"- 费率指纹　{_esc(report['rates_fp'])}",
        "",
        "解压后先从可信渠道核对校验器与清单摘要，再执行下列命令。",
        "",
        "    python -I -B verify.py --manifest-sha256 <独立取得的清单摘要>",
        "",
        "不带摘要参数仅检查包内一致性。清单不能证明签认者身份。CSV 中空白表示无记录或不适用，"
        "有公式风险的字符串前置单引号。原始值及全部帧级事实见 [事实记录](facts.json)。",
        "",
    ]
    if facts["pdf"]:
        lines += [
            "[带图 PDF 摘要](report.pdf)为便携阅读版。完整事实与可检索文字以本报告和附件为准。",
            "",
        ]
    else:
        lines += [f"未生成 PDF。{_esc(facts['pdf_reason'])}。其余核验材料仍完整保留。", ""]
    return "\n".join(lines)


def write_report(folder: Path, facts: dict) -> None:
    for name, rows in _tables(facts).items():
        columns = COLUMNS[name].split()
        out = StringIO(newline="")
        writer = csv.writer(out, quoting=csv.QUOTE_ALL)
        writer.writerow(columns)
        writer.writerows([_cell(row.get(k)) for k in columns] for row in rows)
        atomic_write_text(folder / "csv" / (name + ".csv"), "\ufeff" + out.getvalue())
    atomic_write_text(folder / "report.md", _markdown(facts))

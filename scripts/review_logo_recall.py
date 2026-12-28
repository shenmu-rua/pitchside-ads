"""从冻结的标志验证归档生成独立复核清单。不会启动预测或更新模型阈值。"""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import click
from report_football_ablation import _archive, _file, _read_config
from verify_football_eval import _check

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_json, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.common.paths import AREAS, get_workspace
from pitchside_ads.eval.football_holdout import verify_choice
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.eval.logo_obb import _game_id
from pitchside_ads.eval.service import PREDICTIONS
from pitchside_ads.football.bundle import new_output


def _stats(rows, threshold):
    total = sum(len(row["ground_truth"]) for row in rows)
    active = [d for row in rows for d in row["detections"] if d["score"] >= threshold]
    hits = sum(d["match50"] == "tp" for d in active)
    return {
        "threshold": threshold,
        "tp": hits,
        "fp": len(active) - hits,
        "fn": total - hits,
        "precision": hits / len(active) if active else None,
        "recall": hits / total if total else None,
    }


def plan(rows, threshold, *, min_precision, budget):
    """先复算基线，再逐个完整分数组扫描。前缀精确率可能先降后升。"""
    _check(type(budget) is int and budget >= 0, "复核数量应为非负整数")
    _check(
        type(min_precision) in (float, int) and 0 < min_precision <= 1,
        "最低精确率应在 (0,1]",
    )
    _check(type(threshold) in (float, int) and 0 <= threshold <= 1, "原始阈值不合法")
    base = _stats(rows, threshold)
    ranked = sorted(
        ((row["image"], d) for row in rows for d in row["detections"] if d["score"] < threshold),
        key=lambda item: -item[1]["score"],
    )
    hits = best_hits = base["tp"]
    best = threshold
    extra = 0
    eligible = (base["precision"] or 0) >= min_precision
    if eligible:
        for score, group in groupby(ranked, key=lambda item: item[1]["score"]):
            for _, d in group:
                extra += 1
                hits += d["match50"] == "tp"
            if extra > budget:
                break
            if hits > best_hits and hits / (base["tp"] + base["fp"] + extra) >= min_precision:
                best_hits, best = hits, score
    queue = [
        {"image": image, "score": d["score"], "quad": d["quad"], "status": "review_only"}
        for image, d in ranked
        if d["score"] >= best
    ]
    by_game = {}
    for game in sorted({_game_id(row["image"]) for row in rows}):
        subset = [row for row in rows if _game_id(row["image"]) == game]
        by_game[game] = {
            "base": _stats(subset, threshold),
            "combined": _stats(subset, best),
            "added": sum(_game_id(d["image"]) == game for d in queue),
        }
    return {
        "baseline_meets_floor": eligible,
        "base": base,
        "combined": _stats(rows, best),
        "added": len(queue),
        "by_game": by_game,
    }, queue


def _load(record):
    ref = record["calibration"]
    # 已有消融复核器先拒绝非验证分区，再逐图重算四角匹配及最佳 F1。
    evidence = _archive("logo", record["group"], ref, mirror=False).row
    for key in (
        "seed",
        "model",
        "threshold",
        "weights_sha256",
        "metrics_sha256",
        "split_fp",
        "dataset_fp",
        "lock",
        "training_commit",
        "validation_commit",
        "mlflow_run",
        "primary",
        "secondary",
    ):
        _check(evidence[key] == record[key], f"{ref} 与选模记录的 {key} 不符")
    folder, _ = _read_config(ref, "football-logo-ee", "obb-eval")
    data = _file(folder, PREDICTIONS).read_bytes()
    _check(sha256(data).hexdigest() == evidence["predictions_sha256"], "验证预测回读不一致")
    return evidence, [json.loads(line) for line in data.splitlines()]


def run(target, *, min_precision, budget):
    root = get_workspace()
    _check(
        not target.as_posix().startswith("//")
        and all(
            not target.resolve().is_relative_to(root / area.name)
            and not target.absolute().is_relative_to(root / area.name)
            for area in AREAS.values()
        ),
        "请在运行、数据和配置区之外指定本机新目录",
    )
    choice = read_json(root / "docs" / "exposure-choice.json")
    winner = choice["selected"]
    verify_choice(
        {**winner, "dataset": choice["dataset"], "thresholds_from": winner["calibration"]},
        choice,
    )
    records = [r for r in choice["rows"] if r["group"] == winner["group"]]
    _check(
        choice["task"] == "logo"
        and choice["checkpoints_read"] is True
        and winner in records
        and sorted(r["seed"] for r in records) == list(SEEDS),
        "需要冻结标志模型的完整三种子选模记录",
    )
    results = []
    selected = []
    for record in records:
        evidence, rows = _load(record)
        result, queue = plan(rows, record["threshold"], min_precision=min_precision, budget=budget)
        results.append({"source": evidence, **result})
        if record == winner:
            selected = queue
    _check(
        len({r["source"]["ground_truth_fp"] for r in results}) == 1,
        "三个训练种子的验证标注不一致",
    )
    report = {
        "schema": "football-logo-review-v1",
        "part": "val",
        "choice_fp": choice["fingerprint"],
        "choice_doc_fp": fingerprint_of(choice),
        "selected": winner["calibration"],
        "budget": budget,
        "min_precision": min_precision,
        "results": results,
        "review_fp": fingerprint_of(selected),
    }
    with new_output(target) as folder:
        write_jsonl(folder / "review.jsonl", selected)
        write_json(folder / "report.json", report)
    return report


@click.command()
@click.option("--target", required=True, type=click.Path(path_type=Path))
@click.option("--min-precision", required=True, type=float, help="验证集原框与复核框合计精确率下限")
@click.option("--budget", required=True, type=int, help="每个模型在整个验证集新增的最大框数")
def main(target, min_precision, budget):
    """按曝光项目冻结记录回读标志四角验证集，只生成未确认候选。"""
    try:
        with diagnostics_to_stderr():
            report = run(target, min_precision=min_precision, budget=budget)
    except (
        PitchsideError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ImportError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    for item in report["results"]:
        click.echo(f"{item['source']['seed']}  {item['added']} 个复核框  {item['combined']}")


if __name__ == "__main__":
    main()

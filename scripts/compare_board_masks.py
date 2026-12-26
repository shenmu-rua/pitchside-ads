"""仅用验证归档与原始 valid 标签，配对比较两个三种子广告栏模型。"""

from dataclasses import dataclass
from pathlib import Path

import analyze_board_geometry as source
import click
from PIL import Image
from verify_football_eval import _check, _run, _same, _sweep

from odplatform.common.diagnostics import diagnostics_to_stderr
from odplatform.common.errors import ExitCode, OdpError
from odplatform.common.fileio import read_yaml
from odplatform.common.fingerprint import canonical_json
from odplatform.common.run import CONFIG_FILE
from odplatform.eval import board_masks, board_pairs
from odplatform.eval.football_holdout import BOARD


@dataclass
class _Run:
    seed: int
    summary: dict
    metrics: dict
    rows: list[dict]
    masks: list[Path]
    hashes: dict

    def verify(self, sizes):
        scores = {"threshold": self.metrics["threshold"], **board_masks._metrics(self.rows)}
        _sweep(self.metrics, scores, sizes=sizes)
        _same({k: self.metrics[k] for k in scores}, scores, "验证指标")
        _same(self.metrics["scenes"], board_masks._by_scene(self.rows), "验证分组")
        digest = self.summary["metrics_sha256"]
        _same(self.summary, {**scores, "part": "val", "metrics_sha256": digest}, "验证摘要")
        return {
            "seed": self.seed,
            "metrics_sha256": digest,
            **self.hashes,
            **{
                k: self.metrics[k]
                for k in (
                    "ref",
                    "model",
                    "imgsz",
                    "threshold",
                    "global_iou",
                    "weights_sha256",
                    "recipe_fp",
                    "comparable",
                )
            },
        }


def _read_run(ref):
    dataset = BOARD.partition("@")[0]
    _check(
        isinstance(ref, str) and ref.startswith(f"{dataset}/{board_masks.STAGE}/"),
        "须使用广告栏 mask-eval 的完整验证引用",
    )
    info, metrics, rows, masks, hashes = source._archive(ref)
    _check(metrics["model"].startswith(f"{dataset}/train/"), "训练引用不属于广告栏任务")
    folder, train = _run(metrics["model"], ("train",))
    config = read_yaml(folder / CONFIG_FILE)
    seed = config["framework"]["seed"]
    _check(type(seed) is int and seed >= 0, "训练种子须为非负整数")
    _check(
        config["dataset"] == BOARD
        and all(train["inputs"][k] == metrics[k] for k in ("dataset", "dataset_fp", "recipe_fp"))
        and train["code"]["git_commit"] == metrics["training_commit"],
        "训练记录与验证归档不一致",
    )
    return _Run(seed, info["summary"], metrics, rows, masks, hashes)


def _index(refs):
    _check(isinstance(refs, (list, tuple)) and len(refs) == 3, "请为每组提供三份验证引用")
    runs = {}
    for ref in refs:
        item = _read_run(ref)
        _check(item.seed not in runs, f"同组训练种子 {item.seed} 重复")
        runs[item.seed] = item
    return runs


def compare(baseline, candidate, *, draws=board_pairs.DEFAULT_DRAWS, seed=board_pairs.DEFAULT_SEED):
    """组内可乱序，按各自训练配置中的真实种子对应。保留两组各自入选的验证阈值。"""
    first, second = _index(baseline), _index(candidate)
    _check(first.keys() == second.keys(), "两组训练种子不匹配")
    seeds = sorted(first)
    runs = [side[s] for side in (first, second) for s in seeds]
    keys = ("dataset", "dataset_fp", "raw_fp", "split_fp")
    identity = {k: runs[0].metrics[k] for k in keys}
    for item in runs:
        _same({k: item.metrics[k] for k in keys}, identity, "两组数据指纹")
    labels = source._labels("valid")
    for item in runs:
        _check(
            len(item.rows) == len(labels)
            and [p.name for p in item.masks] == [p.name for p in labels],
            "验证标签、掩膜与逐帧清单不一致",
        )
    paired = board_pairs.BoardPairs(seeds)
    sizes = []
    for i, path in enumerate(labels):
        image = f"valid/{path.name}"
        truth = source._read(path, "P")
        rows = paired.add(image, truth, [source._read(r.masks[i], "L") for r in runs])
        sizes.append((rows[0]["target_pixels"], truth.size))
        for item, row in zip(runs, rows, strict=True):
            _same(item.rows[i], row, f"{item.metrics['ref']} {image}")
    records = [r.verify(sizes) for r in runs]
    return {
        "ok": True,
        "part": "val",
        **identity,
        "valid_label_fp": source.LABEL_FP["valid"],
        "archives": {"baseline": records[:3], "candidate": records[3:]},
        "threshold_deltas": board_pairs.threshold_deltas([r.metrics for r in runs]),
        **paired.report(draws=draws, seed=seed),
    }


@click.command()
@click.option("--baseline", required=True, nargs=3, metavar="REF REF REF", help="三份基线验证归档")
@click.option("--candidate", required=True, nargs=3, metavar="REF REF REF", help="三份候选验证归档")
@click.option(
    "--draws", default=board_pairs.DEFAULT_DRAWS, show_default=True, type=click.IntRange(min=1)
)
@click.option(
    "--seed",
    default=board_pairs.DEFAULT_SEED,
    show_default=True,
    type=click.IntRange(0, 2**32 - 1),
    help="仅用于整帧配对重采样",
)
def main(baseline, candidate, draws, seed):
    """只读验证比较。输出单行 JSON。缺少比赛编号，描述性区间不能作为跨比赛置信区间。"""
    try:
        with diagnostics_to_stderr():
            result = compare(baseline, candidate, draws=draws, seed=seed)
    except (
        OdpError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AttributeError,
        OverflowError,
        Image.DecompressionBombError,
    ) as exc:
        click.echo(canonical_json({"ok": False, "error": str(exc)}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

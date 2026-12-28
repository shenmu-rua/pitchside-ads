"""验证专用。三种子比较 tune、union_edge、同种子概率平均与 tune 水平镜像平均。"""

import json
import sys

import click
import compare_board_masks as pairs
from PIL import Image
from verify_football_eval import _check, _run, _same

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import ExitCode, PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of, hash_file
from pitchside_ads.common.paths import get_workspace, raw_source_dir
from pitchside_ads.common.run import CONFIG_FILE
from pitchside_ads.eval import board_geometry as geometry
from pitchside_ads.eval import board_masks, board_pairs
from pitchside_ads.eval.football_holdout import BOARD
from pitchside_ads.models import board_union

GRID = [i / 20 for i in range(1, 20)]
RGB_FP = "fp1:sha256:a877eee7f31f6b61c12adc0c31f956a937a8c8ac732ecf1d8ea4f8722bd0985c"
METHODS = ("T", "E", "ET", "TF")


def _sources():
    groups = read_yaml(get_workspace() / "docs/soccernet-validation.yaml")["groups"]
    verified = pairs.compare(groups["tune"], groups["union_edge"], draws=1)
    _check(verified["seeds"] == [42, 137, 2026], "先导验证种子不符")
    for side, group in verified["archives"].items():
        for item in group:
            folder, _ = _run(item["ref"], (board_masks.STAGE,))
            cfg = read_yaml(folder / CONFIG_FILE)
            folder, _ = _run(item["model"], ("train",))
            train = read_yaml(folder / CONFIG_FILE)
            tune = side == "baseline"
            fw = train["framework"]
            _check(
                train["trainer"]["name"] == ("board-refine" if tune else "board-union")
                and fw["edge_gain"] == (0 if tune else 1)
                and (
                    not tune
                    or (fw["phase"] is False and fw["fragment_gain"] == fw["background_gain"] == 0)
                ),
                "验证清单的训练组别与先导方案不符",
            )
            _check(
                cfg["predictor"] == "board-union"
                and cfg["arch"] == board_union.ARCH
                and cfg["imgsz"] == pairs.source.IMGSZ
                and cfg["thresholds"] == GRID
                and cfg["operator"] == ">="
                and cfg["half"] is False
                and cfg["retina_masks"] is False
                and set(cfg["params"]) == {"imgsz", "device"}
                and cfg["params"]["imgsz"] == cfg["imgsz"],
                "仅接受未经镜像的 960 稠密验证归档与 19 档阈值",
            )
    return verified


def _network(item):
    folder, train = _run(item["model"], ("train",))
    file = train["summary"]["weights"]
    path = folder / file
    _check(
        file == "framework/weights/best.pt"
        and path.resolve().is_relative_to(folder.resolve())
        and hash_file(path) == item["weights_sha256"],
        "训练权重路径或摘要不符",
    )
    model, args = board_union.load_network(path, "cpu", expected_arch=board_union.ARCH)
    _check(args["imgsz"] == item["imgsz"], "网络长边与归档不一致")
    return model


def _side(truth):
    ids, stats, area, angle, long = geometry._regions(truth.astype("uint8"))
    edge = (stats[:, 0] == 0) | (stats[:, 0] + stats[:, 2] == truth.shape[1])
    selected = (area >= geometry.MIN_LARGE) & (angle >= 8) & long & edge
    _, np = geometry._libraries()
    return np.r_[False, selected][ids]


def _frame(truth, rgb, models):
    _, np = geometry._libraries()
    side = _side(truth)
    mirror = np.ascontiguousarray(rgb[:, ::-1])

    def predict(net, pixels):
        return board_union.probability_map(net, pixels, pairs.source.IMGSZ, "cpu")

    def counts(prob):
        levels, rows = board_masks._score_probabilities(truth, prob, GRID)
        hits = np.bincount(levels[side], minlength=len(GRID) + 1)[:0:-1].cumsum()[::-1]
        return [[r["intersection"], r["union"], int(h)] for r, h in zip(rows, hits, strict=True)]

    table = []
    for tune, edge in models:
        t, e = predict(tune, rgb), predict(edge, rgb)
        f = predict(tune, mirror)[:, ::-1]
        table.append([counts(p) for p in (t, e, (e + t) / 2, (t + f) / 2)])
    return {"side": int(side.sum()), "table": table}


def _rebuild(proof):
    import torch

    torch.set_num_threads(1)
    _, np = geometry._libraries()
    root = raw_source_dir(BOARD.partition("@")[0]) / "images/valid"
    files = pairs.source._files(root)
    labels = pairs.source._labels("valid")
    _check([p.name for p in files] == [p.name for p in labels], "验证 RGB 与标签清单不一致")
    _check(
        fingerprint_of([[p.name, p.stat().st_size, hash_file(p)] for p in files]) == RGB_FP,
        "验证 RGB 摘要不符",
    )
    groups = [[_network(r) for r in proof["archives"][key]] for key in board_pairs.SIDES]
    models = list(zip(*groups, strict=True))
    for image, path in zip(files, labels, strict=True):
        truth = pairs.source._read(path, "P") == 1
        with Image.open(image) as im:
            _check(
                im.getexif().get(274, 1) == 1 and im.size == truth.shape[::-1], "图像方向或尺寸不符"
            )
            yield _frame(truth, np.asarray(im.convert("RGB")), models)


def _summary(proof, frames):
    _, np = geometry._libraries()
    n = len(proof["frames"])
    truth = np.array([r["target_pixels"] for r in proof["frames"]], np.int64)
    net = np.array([r["net_frame"] for r in proof["frames"]])
    side = np.array([r["side"] for r in frames])
    table = np.array([r["table"] for r in frames])
    ref = proof["components"]["large_oblique_side"]
    _check(
        table.shape == (n, 3, 4, len(GRID), 3)
        and side.shape == (n,)
        and table.dtype.kind == side.dtype.kind == "i"
        and (table >= 0).all()
        and (table <= 1920 * 1080).all()
        and (side >= 0).all()
        and (side <= truth).all()
        and (np.diff(table, axis=3) <= 0).all()
        and side.sum() == ref["target_pixels"]
        and (side > 0).sum() == ref["frames"],
        "三种子验证计数、阈值顺序或触边规模不符",
    )
    tp, union, covered = np.moveaxis(table, -1, 0)
    _check(
        (tp <= truth[:, None, None, None]).all()
        and (union >= truth[:, None, None, None]).all()
        and (tp - covered <= (truth - side)[:, None, None, None]).all()
        and (np.diff(tp - covered, axis=3) <= 0).all()
        and (covered <= side[:, None, None, None]).all()
        and (covered <= tp).all(),
        "像素命中数超过前景或并集计数无效",
    )
    active = side > 0
    methods, chosen = {}, {}
    avg = board_pairs._average

    def score(x):
        def iou(rows):
            a = x[rows].sum(0)
            return avg(a[:, 0] / a[:, 1]) if rows.any() else None

        t, u, h = x.sum(0).T
        return {
            "iou": avg(t / u),
            "net_iou": iou(net),
            "side_frame_iou": iou(active),
            "side_recall": avg(h / side.sum()) if active.any() else None,
            "fn": avg(truth.sum() - t),
            "fp": avg(u - truth.sum()),
        }

    def best(totals):
        scores = totals[..., 0] / totals[..., 1]
        return len(GRID) - 1 - np.argmax(scores[..., ::-1], axis=-1)

    for j, name in enumerate(METHODS):
        y = table[:, :, j]
        totals = y.sum(0)
        index = best(totals)
        chosen[name] = y[:, np.arange(3), index]
        methods[name] = {
            "thresholds": [GRID[i] for i in index],
            "chosen": score(chosen[name]),
            "fixed30": score(y[:, :, GRID.index(0.30)]),
            "fixed45": score(y[:, :, GRID.index(0.45)]),
            "leave_one_out": score(y[np.arange(n)[:, None], np.arange(3), best(totals - y)])
            if n > 1
            else None,
        }

    def paired(hit, denom):
        ratios = hit.sum(0) / denom.sum(0)
        changes = hit / denom
        return {
            "delta": avg(ratios[1] - ratios[0]),
            "frame_wins": int(((changes[:, 1] - changes[:, 0]).mean(1) > 0).sum()),
            "p95": board_pairs._interval(
                hit, denom, board_pairs.DEFAULT_DRAWS, board_pairs.DEFAULT_SEED
            ),
        }

    pairs_out = {}
    for before, after in (("T", "ET"), ("T", "TF"), ("TF", "ET")):
        hits, unions, side_hits = np.moveaxis(np.stack([chosen[before], chosen[after]], 1), -1, 0)
        pairs_out[f"{before}_to_{after}"] = {
            "iou": paired(hits, unions),
            "side_recall": paired(
                side_hits[active], np.broadcast_to(side[:, None, None], hits.shape)[active]
            )
            if active.any()
            else None,
        }
    return {"methods": methods, "paired": pairs_out}


def analyze(from_counts=None):
    cv2, _ = geometry._libraries()
    cv2.setNumThreads(1)
    proof = _sources()
    keys = ("part", "dataset", "dataset_fp", "split_fp", "seeds", "archives", "valid_label_fp")
    inputs = {k: proof[k] for k in keys}
    inputs.update(
        schema="soccernet-board-fusion-v1",
        valid_rgb_fp=RGB_FP,
        methods=list(METHODS),
        thresholds=GRID,
        images=[r["image"] for r in proof["frames"]],
    )
    if from_counts is None:
        counts = {"inputs": inputs, "frames": list(_rebuild(proof))}
    else:
        counts = json.load(sys.stdin)["counts"]
        _check(fingerprint_of(counts) == from_counts, "输入计数指纹不符")
        _same(counts["inputs"], inputs, "归档与计数来源")
    group = proof["components"]["large_oblique_side"]
    return {
        "ok": True,
        "mode": "replay" if from_counts else "cpu",
        "counts": counts,
        "counts_fp": fingerprint_of(counts),
        "side": {k: group[k] for k in ("components", "frames", "target_pixels")},
        "draws": board_pairs.DEFAULT_DRAWS,
        "seed": board_pairs.DEFAULT_SEED,
        **_summary(proof, counts["frames"]),
    }


@click.command()
@click.option("--rebuild", is_flag=True, help="显式使用本地训练权重，在验证 RGB 上重建概率。")
@click.option("--from-counts", metavar="FP", help="从标准输入复算此前的 JSON，须提供其 counts_fp。")
def main(rebuild, from_counts):
    """只读探索。帧级区间固定已选阈值，不代表跨比赛置信区间。"""
    if rebuild == (from_counts is not None):
        raise click.UsageError("请单独选择 --rebuild 或 --from-counts FP")
    try:
        with diagnostics_to_stderr():
            result = analyze(from_counts)
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AttributeError,
        RuntimeError,
        ImportError,
        OverflowError,
        Image.DecompressionBombError,
    ) as exc:
        click.echo(canonical_json({"ok": False, "error": str(exc)}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

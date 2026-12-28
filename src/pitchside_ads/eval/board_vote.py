"""冻结验证模型的离线配对对照，不更改推理配置。"""

from dataclasses import dataclass

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.football_holdout import verify_choice
from pitchside_ads.eval.football_selection import SEEDS

MODES = ("baseline", "majority", "anchored", "all_union")


def supplemental_candidates(primary, expanded):
    """只按分数和原帧四角去重，保留主结果，不携带真值或品牌。"""
    from pitchside_ads.eval.logo_obb import _quad, quad_iou

    accepted = [_quad(item["quad"]) for item in primary]
    extra = []
    for item in sorted(expanded, key=lambda item: -item["score"]):
        points = _quad(item["quad"])
        if any(quad_iou(points, other) >= 0.5 for other in accepted):
            continue
        accepted.append(points)
        extra.append(dict(quad=item["quad"], score=item["score"], status="review_only"))
    return extra


def review_delta(primary, extra):
    """只匹配主结果漏掉的目标，原有命中不能被新框替代。"""
    from pitchside_ads.eval.logo_obb import _quad, quad_iou

    pending = {i: _quad(t["quad"]) for i, t in enumerate(primary["targets"]) if t["hit"] is None}
    recovered = []
    fp = 0
    outside = 0
    for row in extra:
        points = _quad(row["quad"])
        overlap, i = max(((quad_iou(points, q), i) for i, q in pending.items()), default=(0, None))
        if overlap >= 0.5:
            recovered.append(i)
            del pending[i]
        else:
            x, y = points.mean(axis=0)
            if any(a <= x < c and b <= y < d for a, b, c, d in primary["regions"]):
                fp += 1
            else:
                outside += 1
    return dict(recovered=recovered, fp=fp, outside=outside)


def vote_masks(primary, second, third, visibility):
    """每个种子先按自身校准输出布尔掩膜，整帧门槛在表决后应用。"""
    import numpy as np

    for mask in (primary, second, third):
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != bool
            or mask.ndim != 2
            or mask.size == 0
            or mask.shape != primary.shape
        ):
            raise ConfigError("需要三张同尺寸的二维布尔掩膜")
    empty = np.zeros_like(primary)
    baseline = primary if visibility(int(primary.sum()), primary.size) else empty
    majority = (primary & (second | third)) | (second & third)
    if not visibility(int(majority.sum()), majority.size):
        return dict(baseline=baseline, majority=empty, anchored=empty, all_union=empty)
    return dict(
        baseline=baseline,
        majority=majority,
        anchored=primary | majority,
        all_union=primary | second | third,
    )


def check_member(snapshot, row):
    board = snapshot["board"]
    if (
        board["task"] != "segment"
        or board["part"] != "val"
        or board["simulated"]
        or board["calibration_sha256"] != row["metrics_sha256"]
        or any(
            board[k] != row[k]
            for k in (
                "model",
                "calibration",
                "dataset_fp",
                "split_fp",
                "threshold",
                "weights_sha256",
                "imgsz",
            )
        )
    ):
        raise ConfigError("表决成员与冻结验证记录不一致")


@dataclass
class BoardVote:
    models: tuple
    evidence: dict

    def predict(self, image, visibility):
        masks = [model.board.predict(image, image.size) for model in self.models]
        if any(m.shape != (image.height, image.width) for m in masks):
            raise ConfigError("表决掩膜尺寸与原图不符")
        return vote_masks(*masks, visibility)

    def verify(self):
        for model in self.models:
            model.verify()


def load_vote(models, snapshot, loaded, choice):
    """只加载入选组的其余两个种子。逐项对齐本机验证归档。"""
    winner = choice["selected"]
    verify_choice(
        {**winner, "dataset": choice["dataset"], "thresholds_from": winner["calibration"]}, choice
    )
    rows = [r for r in choice["rows"] if r["group"] == winner["group"]]
    if len(rows) != 3 or sorted(r["seed"] for r in rows) != sorted(SEEDS) or winner not in rows:
        raise ConfigError("须包含入选组的三个不同种子")
    check_member(snapshot, winner)
    runners = [loaded]
    members = [dict(seed=winner["seed"], board=snapshot["board"])]
    for row in sorted(rows, key=lambda r: r["seed"]):
        if row == winner:
            continue
        pin = models.snapshot(board=row["calibration"], device=snapshot["device"])
        check_member(pin, row)
        runners.append(models.load(pin))
        members.append(dict(seed=row["seed"], board=pin["board"]))
    return BoardVote(tuple(runners), dict(choice_fp=choice["fingerprint"], members=members))

"""Replay the POR–ESP development study. No online defaults or commercial rates are changed."""

import argparse
import csv
import hashlib
import json
import logging
import runpy
from bisect import bisect_left
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from math import prod
from pathlib import Path

from pitchside_ads.common.fileio import write_json
from pitchside_ads.football.exposure import Rate, Rules

SOURCE = "https://vietnamnet.vn/30-giay-quang-cao-tran-chung-ket-world-cup-2018-gia-500-trieu-dong-i375747.html"
# Visual audit, zero-based tile numbers. Ambiguous / incomplete marks are negative.
NEGATIVE = (
    {0, 2, 4, 14, 15, 20, 23, 25, 27, 31, 32, 37, 43},
    {1, 9, 11, 15, 21, 25, 26, 31, 39, 43, 44, 45},
)
INDEX_SHA = "051f33ba61171af28ffef8c9bd2bc9420f3960e70169f485ff7e6915e3037655"
SCORES_SHA = "dfb2a8a494ab92340fd1c9cda658cc652d3f7faa51bec59d63dbb526e942e862"
QUALITY_SHA = "9d7ac16984aa701028280f02a5e0de8bbe059a85a39989684dd79ff0b5e7d931"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Study input mismatch: {path.name}")
    return data


def detect(raw, duration):
    import cv2
    import numpy as np

    lines = raw.decode().splitlines()
    times = [round(Decimal(x.split("pts_time:")[1]) * 1000) for x in lines[::2]]
    scores = [int(Decimal(x.split("lavfi.scd.score=")[1]) * 1000) for x in lines[1::2]]
    if (
        len(scores) != len(times)
        or not times
        or times[0] != 0
        or times[-1] >= duration
        or any(b <= a for a, b in pairwise(times))
    ):
        raise ValueError("Incomplete or unordered scores")
    # FFmpeg outputs thousandths of a percent. Use the original integer resolution.
    split = bisect_left(times, duration // 2)
    if not split or split == len(times):
        raise ValueError("Missing temporal split")
    threshold, _ = cv2.threshold(
        np.asarray(scores[:split], dtype=np.uint16), 0, 65535, cv2.THRESH_OTSU
    )
    cuts = [
        times[j]
        for j in range(1, len(times))
        if scores[j] > threshold
        and scores[j] > scores[j - 1]
        and (j + 1 == len(times) or scores[j] >= scores[j + 1])
    ]
    return cuts, threshold / 1000, len(times)


def sample(quality):
    data = quality["samples"]
    mid = len(data) // 2
    for k, neg in enumerate(NEGATIVE):
        pool = [(j, h) for j in range(k * mid, (k + 1) * mid) for h in range(len(data[j]))]
        if len(pool) < 48:
            raise ValueError("Incomplete quality sample")
        for n in range(48):
            j, h = pool[n * len(pool) // 48]
            a, _, c = data[j][h]
            yield dict(
                split=k, tile=n, frame=j, hit=h, area=a, clarity=c, readable=int(n not in neg)
            )


def loss(rows, area, clarity):
    return sum(
        (min(1, x["area"] / area) * min(1, x["clarity"] / clarity) - x["readable"]) ** 2
        for x in rows
    ) / len(rows)


def fit(rows):
    train = [x for x in rows if x["split"] == 0]
    valid = [x for x in rows if x["split"] == 1]
    if not valid or {x["readable"] for x in train} != {0, 1}:
        raise ValueError("Both classes and validation required")
    _, area, clarity = min(
        (loss(train, a, c), a, c)
        for a in {x["area"] for x in train if x["area"] > 0}
        for c in {x["clarity"] for x in train if x["clarity"] > 0}
    )
    prevalence = sum(x["readable"] for x in train) / len(train)
    return dict(
        area=area,
        clarity=clarity,
        constant=sum((x["readable"] - prevalence) ** 2 for x in valid) / len(valid),
        area_only_change=loss(valid, area, 1),
        clarity_only_change=loss(valid, Rules().full_area_ratio, clarity),
        baseline=loss(valid, Rules().full_area_ratio, 1),
        validation=loss(valid, area, clarity),
        training=loss(train, area, clarity),
    )


def replay(root, out):
    idx = json.loads(checked(root / "live/index.json", INDEX_SHA))
    q = json.loads(checked(root / "live/quality.json", QUALITY_SHA))
    scores = checked(root / "scdet.txt", SCORES_SHA)
    end = q["duration_ms"]
    cuts, threshold, count = detect(scores, end)
    labels = list(sample(q))
    fitted = fit(labels)
    out.mkdir(exist_ok=True, parents=True)
    study = dict(
        index=INDEX_SHA,
        quality=QUALITY_SHA,
        scores=SCORES_SHA,
        frames=count,
        threshold=threshold,
        cuts=cuts,
        labels=labels,
        fit=fitted,
    )
    # PTS from source-frame inspection. Only valid for the pinned development package.
    automatic = dict(q, cuts_ms=sorted(set(cuts + q["cuts_ms"])))
    rejected = {743040, 743160, 1639200, 1639400, 2291800}
    excluded = [
        (1639200, 1639440),
        (2646360, 2647160),
        (2663040, 2663320),
        (2670680, 2671040),
        (2679800, 2680160),
        (2684600, 2684960),
        (2689560, 2689760),
        (2693960, 2694760),
    ]
    study.update(rejected=sorted(rejected), excluded_ms=excluded)
    corrected = dict(
        q,
        cuts_ms=sorted((set(cuts) - rejected) | set(q["cuts_ms"]) | {a for a, _ in excluded}),
        excluded_ms=excluded,
    )
    write_json(out / "quality-cuts.json", corrected)
    report = runpy.run_path(str(Path(__file__).with_name("review_match.py")))["exposure_report"]
    rules = Rules(version="example-v1-provisional", min_score=0)
    rate = Rate(
        0, end, 200_000_000, reference_ms=30000, currency="VND", source=SOURCE, scenario=True
    )
    variants = {"original": (q, rules), "automatic": (automatic, rules), "cuts": (corrected, rules)}
    if fitted["validation"] < fitted["baseline"]:
        # Preserve the original eligibility gate on the unscaled edge measurement.
        scale = fitted["clarity"]
        if scale < rules.min_clarity:
            raise ValueError("Clipping would change eligibility")
        scaled = dict(
            corrected,
            samples=[[[a, p, min(1, c / scale)] for a, p, c in row] for row in q["samples"]],
        )
        trial = replace(
            rules,
            version="readability-pilot",
            full_area_ratio=fitted["area"],
            min_clarity=rules.min_clarity / scale,
        )
        variants["readability"] = (scaled, trial)
    for key, value in dict(
        position_floor=1, clutter_penalty=0, min_area_ratio=0, min_duration_ms=0, min_clarity=0
    ).items():
        variants["neutral_" + key] = (corrected, replace(rules, **{key: value}))
    study["runs"] = {}
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["试验", "品牌", "有效秒", "连续段", "等效秒", "VTV小组赛情景VND（非本片报价）"]
        )
        for name, (data, policy) in variants.items():
            result = report(idx, data, {}, study_rules=policy, study_rate=rate)
            study["runs"][name] = {k: result[k] for k in ("known_ms", "rules", "rates", "rules_fp")}
            seen = set()
            for b in result["brands"]:
                total = Fraction()
                for interval in b["intervals"]:
                    for s in interval["segments"]:
                        start, stop = s["start_ms"], s["end_ms"]
                        key = (b["brand_id"], start)
                        if key in seen or bisect_left(data["cuts_ms"], stop) != bisect_left(
                            data["cuts_ms"], start + 1
                        ):
                            raise ValueError("Duplicate or cross-cut time")
                        seen.add(key)
                        if any(start < b and stop > a for a, b in data.get("excluded_ms", [])):
                            raise ValueError("Included transition")
                        quality = Fraction(s["quality_fraction"])
                        if abs(prod(s["weights"].values()) - quality) > 1e-12:
                            raise ValueError("Quality mismatch")
                        total += (stop - start) * quality
                value = b["valuation"]
                amount = Decimal(value["amount"])
                cents = total * Fraction(rate.price) * 100 / rate.reference_ms
                if (
                    abs(total - b["equivalent_ms"]) > 1e-5
                    or amount * 100 != (cents + Fraction(1, 2)) // 1
                ):
                    raise ValueError("Reconciliation failed")
                writer.writerow(
                    [
                        name,
                        b["brand_id"],
                        b["duration_ms"] / 1000,
                        b["count"],
                        float(total / 1000),
                        amount,
                    ]
                )
            if name in ("cuts", "readability"):
                write_json(out / f"{name}.json", result)
            logging.info("%s %d", name, result["known_ms"])
    write_json(out / "study.json", study)
    logging.info("%d peaks above %s, fit %s", len(cuts), threshold, fitted)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.root, args.out)

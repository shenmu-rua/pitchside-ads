"""Measure visible mark quality from a two-sample review package and source masks."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from pitchside_ads.common.fileio import write_json
from pitchside_ads.football.exposure import Rules
from pitchside_ads.football.registry import STAGES


def boundaries(video):
    from threading import Event

    from pitchside_ads.football.media import MediaStats

    stats = MediaStats("file", "pts", False, 2.0)
    previous = 0
    cuts = []
    sampler = STAGES.get("media-sampler")(sample_fps=2.0)
    for sample in sampler(video, stats, Event()):
        if previous != sample.cut_id or sample.gap_before_ms:
            cuts.append(sample.start_ms)
        previous = sample.cut_id
    if stats.stop_reason != "eof" or not stats.nominal_fps:
        raise ValueError("Incomplete source timing")
    return cuts, round(1000 / stats.nominal_fps)


def measure(package: Path, video: Path, masks: Path, duration_ms: int):
    import cv2
    import numpy as np
    from PIL import Image

    raw = (package / "index.json").read_bytes()
    index = json.loads(raw)
    with video.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != index["video_sha256"]:
            raise ValueError("Video digest mismatch")
    quality = STAGES.get("visibility-quality")()
    rules = Rules()
    capture = cv2.VideoCapture(str(video))
    samples = []
    try:
        for i, (pts, hits) in enumerate(index["frames"]):
            source = masks / ("bands" if i % 2 else "between")
            key = i // 2
            actual, regions = json.loads((source / f"{key}.json").read_bytes())
            if round(actual) != pts or not 0 <= pts < duration_ms:
                raise ValueError(f"Mask timestamp mismatch at {pts}")
            while capture.grab():
                current = round(capture.get(cv2.CAP_PROP_POS_MSEC))
                if current >= pts:
                    break
            else:
                raise ValueError("Unexpected end of source")
            if current != pts:
                raise ValueError(f"Frame not found at {pts}")
            row = []
            if hits:
                ok, bgr = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {pts}")
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                mask = np.zeros(bgr.shape[:2], bool)
                for j, (x, y, right, bottom) in enumerate(regions):
                    patch = cv2.imread(str(source / f"{key}-{j}m.png"), cv2.IMREAD_GRAYSCALE)
                    if patch is None or patch.shape != (bottom - y, right - x):
                        raise ValueError(f"Missing mask at {pts}")
                    mask[y:bottom, x:right] |= patch > 0
                for _, quad, _ in hits:
                    value = quality(
                        image, mask, tuple(v for point in quad for v in point), rules=rules
                    )
                    row.append([value.area_ratio, value.position, value.clarity])
            samples.append(row)
            if i % 300 == 0:
                logging.info("Measured %d samples", i)
    finally:
        capture.release()
    cuts, frame_ms = boundaries(video)
    return dict(
        cuts_ms=cuts,
        frame_ms=frame_ms,
        index_sha256=hashlib.sha256(raw).hexdigest(),
        duration_ms=duration_ms,
        nominal_ms=500,
        quality="visibility-quality-v1",
        samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("duration_ms", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    write_json(args.package / "quality.json", measure(**vars(args)))

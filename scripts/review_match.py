"""Launch a local desktop review against an exported local match package."""

import argparse
import getpass
import hashlib
import json
import logging
import os
import re
import secrets
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path


def exposure_report(
    index, quality, actions, price=None, *, confirmed=False, study_rules=None, study_rate=None
):
    """Adapt the review package to the existing exposure stage, without synthesizing model scores."""
    from bisect import bisect_right

    from pitchside_ads.football.exposure import Candidate, Observation, Rate, Rules
    from pitchside_ads.football.registry import STAGES

    frames = index["frames"]
    duration = quality["duration_ms"]
    period = quality["nominal_ms"]
    cuts = quality["cuts_ms"]
    excluded = quality.get("excluded_ms", [])
    if any(not 0 <= a < b <= duration or a not in cuts for a, b in excluded):
        raise ValueError("Invalid excluded transition")
    if period <= 0 or duration <= 0 or cuts != sorted(cuts):
        raise ValueError("Invalid observation boundaries")
    names = [b["name"] for b in index["brands"]]
    if len(set(names)) != len(names):
        raise ValueError("Brand identity must be unique")
    rows = []
    for t, ((start, hits), values) in enumerate(zip(frames, quality["samples"], strict=True)):
        stop = frames[t + 1][0] if t + 1 < len(frames) else duration
        cut = bisect_right(cuts, start)
        if stop - start > period + quality["frame_ms"]:
            stop = start + period
        if cut < len(cuts):
            stop = min(stop, cuts[cut])
        if not 0 <= start < stop <= duration:
            raise ValueError("Invalid sample interval")
        if any(a <= start < b for a, b in excluded):
            continue
        active = []
        for i, ((brand, _, _), factors) in enumerate(zip(hits, values, strict=True)):
            key = f"{t}-{i}"
            state = actions.get(key, 0)
            if state == 2 or (confirmed and state != 1):
                continue
            area, position, clarity = factors
            active.append(Candidate(key, names[brand], 0.0, area, position, clarity, f"sample:{t}"))
        rows.append(Observation(start, stop, str(cut), bool(hits), tuple(active)))
    # The package stores post-filtered hypotheses, with no calibrated recognition scores.
    rules = Rules(
        version="example-v1-reviewed" if confirmed else "example-v1-provisional", min_score=0
    )
    rates = (
        [Rate(0, duration, price, source="用户输入的单一时段情景", scenario=True)] if price else []
    )
    if study_rate is not None:
        if price is not None or not study_rate.scenario:
            raise ValueError("Study requires a single scenario rate")
        rates = [study_rate]
    return STAGES.get("exposure")()(index["video_sha256"], rows, study_rules or rules, rates=rates)


def per_sample(report, index):
    """Keep an auditable link to the one winning observation for each active brand."""
    groups = {}
    valid = [interval for b in report["brands"] for interval in b["intervals"]]
    for interval in [*valid, *report["short"]]:
        for segment in interval["segments"]:
            groups.setdefault(segment["start_ms"], set()).add(interval["brand_id"])
    names = [b["name"] for b in index["brands"]]
    result = {}
    for interval in valid:
        name = interval["brand_id"]
        for segment in interval["segments"]:
            frame, hit = map(int, segment["candidate_id"].split("-"))
            start = segment["start_ms"]
            span = segment["end_ms"] - start
            result[f"{frame}-{names.index(name)}"] = dict(
                winner=hit,
                eligible=len(segment["candidate_ids"]),
                ms=span,
                equivalent_ms=span * segment["quality"],
                peers=sorted(groups[start] - {name}),
                weights=segment["weights"],
            )
    return result


def value_summary(index, quality, actions, price=None):
    report = exposure_report(index, quality, actions, price)
    approved = exposure_report(index, quality, actions, price, confirmed=True)
    verified = {b["brand_id"]: b for b in approved["brands"]}
    results = {b["brand_id"]: b for b in report["brands"]}
    rows = []
    for brand in index["brands"]:
        name = brand["name"]
        b = results.get(name, {})
        segments = [s for interval in b.get("intervals", []) for s in interval["segments"]]
        duration = b.get("duration_ms", 0)
        # Descriptive time averages only. EMV always uses each winning segment's joint weight.
        weights = {
            key: sum((s["end_ms"] - s["start_ms"]) * s["weights"][key] for s in segments) / duration
            if duration
            else 0
            for key in ("area", "position", "clarity", "clutter")
        }
        checked = verified.get(name, {})
        rows.append(
            dict(
                name=name,
                duration_ms=duration,
                equivalent_ms=b.get("equivalent_ms", 0),
                amount=b.get("valuation", {}).get("amount"),
                intervals=b.get("count", 0),
                confirmed_ms=checked.get("duration_ms", 0),
                confirmed_eq=checked.get("equivalent_ms", 0),
                confirmed_amount=checked.get("valuation", {}).get("amount"),
                **weights,
            )
        )
    return dict(
        by_sample=per_sample(report, index),
        rows=rows,
        known_ms=report["known_ms"],
        duration_ms=quality["duration_ms"],
        confirmed_known_ms=approved["known_ms"],
        price=price,
        confirmed_hits=sum(v == 1 for v in actions.values()),
    )


def review_app(folder: Path, token: str, video: Path | None, *, evidence: Path | None = None):
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import FileResponse, StreamingResponse

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    raw = (folder / "index.json").read_bytes()
    index = json.loads(raw)
    run = hashlib.sha256(raw).hexdigest()
    if video and not index.get("video_sha256"):
        raise ValueError("Video requires digest in index")
    if video:
        with video.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != index["video_sha256"]:
                raise ValueError("Video digest mismatch")
    history = folder / f"review-{run}.jsonl"
    if history.is_symlink():
        raise ValueError("Invalid history path")
    lock = threading.Lock()
    actions = {}
    if history.exists():
        for line in history.read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            actions[record["key"]] = record["after"]

    measures = evidence if evidence is not None else folder / "quality.json"
    if evidence is not None and (not evidence.is_file() or evidence.is_symlink()):
        raise ValueError("Missing quality evidence")
    quality = None
    if measures.is_file() and not measures.is_symlink():
        quality = json.loads(measures.read_bytes())
        if quality["index_sha256"] != run or quality.get("quality") != "visibility-quality-v1":
            raise ValueError("Quality evidence mismatch")

    @app.get("/api/v1/review/value")
    def value(price: str | None = None, authorization: str = Header(default="")):
        authorize(authorization)
        if quality is None:
            raise HTTPException(404)
        if price is not None and not re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,2})?", price):
            raise HTTPException(400)
        with lock:
            snapshot = actions.copy()
        return value_summary(index, quality, snapshot, price)

    def authorize(authorization):
        if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(403)

    @app.post("/api/v1/review/decision/{frame}/{hit}/{action}")
    def decide(frame: int, hit: int, action: int, authorization: str = Header(default="")):
        authorize(authorization)
        if action not in (0, 1, 2) or not 0 <= frame < len(index["frames"]):
            raise HTTPException(400)
        ms, boxes = index["frames"][frame]
        if not 0 <= hit < len(boxes):
            raise HTTPException(400)
        key = f"{frame}-{hit}"
        with lock:
            row = dict(
                key=key,
                ms=ms,
                box=boxes[hit],
                before=actions.get(key, 0),
                after=action,
                reason=["撤销", "核对品牌名或商标", "非品牌、误认或框不准"][action],
                operator=getpass.getuser(),
                timestamp=time.time(),
                source=run,
            )
            with history.open("a", encoding="utf8") as out:
                out.write(json.dumps(row) + "\n")
                out.flush()
                os.fsync(out.fileno())
            actions[key] = action
        return {"saved": True}

    @app.get("/api/v1/review/play/{ms}")
    def play(ms: int, authorization: str = Header(default="")):
        authorize(authorization)
        if not video or not 0 <= ms <= index["frames"][-1][0]:
            raise HTTPException(400)

        def frames():
            import cv2

            cap = cv2.VideoCapture(str(video))
            try:
                if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_MSEC, ms):
                    raise RuntimeError("Video seek failed")
                while cap.grab():
                    pts = round(cap.get(cv2.CAP_PROP_POS_MSEC))
                    if pts < ms:
                        continue
                    ok, img = cap.retrieve()
                    if not ok:
                        raise RuntimeError("Video decode failed")
                    small = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
                    yield struct.pack("<Q", pts) + cv2.cvtColor(small, cv2.COLOR_BGR2RGBA).tobytes()
                yield struct.pack("<Q", 2**64 - 1)
            finally:
                cap.release()

        return StreamingResponse(frames(), media_type="application/octet-stream")

    @app.get("/api/v1/review/{file}")
    def resource(file: str, authorization: str = Header(default="")):
        authorize(authorization)
        if file == "index.json":
            with lock:
                return dict(
                    index,
                    actions=actions.copy(),
                    video=video is not None,
                    valuation=quality is not None,
                )
        if not re.fullmatch(r"index\.json|b[0-9]+\.png|[0-9]+\.jpg", file):
            raise HTTPException(404)
        path = (folder / file).resolve()
        if path.parent != folder or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("desktop", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--evidence", type=Path, help="Explicit quality file for this index")
    args = parser.parse_args()
    folder = args.package.resolve(strict=True)
    binary = args.desktop.resolve(strict=True)
    if not (folder / "index.json").is_file():
        parser.error("Missing review index")
    token = secrets.token_hex(32)
    app = review_app(
        folder,
        token,
        args.video.resolve(strict=True) if args.video else None,
        evidence=args.evidence,
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Review service unavailable")
                time.sleep(0.05)
            env = dict(os.environ, PITCHSIDE_REVIEW_PORT=port, PITCHSIDE_REVIEW_KEY=token)
            with subprocess.Popen([str(binary)], env=env) as desktop:
                logging.info("Review desktop %d", desktop.pid)
                if desktop.wait():
                    raise RuntimeError("Desktop failed")
        finally:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == "__main__":
    main()

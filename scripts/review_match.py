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


def review_app(folder: Path, token: str, video: Path | None):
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
                return dict(index, actions=actions.copy(), video=video is not None)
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
    args = parser.parse_args()
    folder = args.package.resolve(strict=True)
    binary = args.desktop.resolve(strict=True)
    if not (folder / "index.json").is_file():
        parser.error("Missing review index")
    token = secrets.token_hex(32)
    app = review_app(folder, token, args.video.resolve(strict=True) if args.video else None)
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

"""Launch a read-only desktop review against an exported local match package."""

import argparse
import logging
import os
import re
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path


def main() -> None:
    import uvicorn
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import FileResponse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("desktop", type=Path)
    args = parser.parse_args()
    folder = args.package.resolve(strict=True)
    binary = args.desktop.resolve(strict=True)
    if not (folder / "index.json").is_file():
        parser.error("Missing review index")
    token = secrets.token_hex(32)
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @app.get("/api/v1/review/{file}")
    def resource(file: str, authorization: str = Header(default="")) -> FileResponse:
        if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(403)
        if not re.fullmatch(r"index\.json|b[0-9]+\.png|[0-9]+\.jpg", file):
            raise HTTPException(404)
        path = (folder / file).resolve()
        if path.parent != folder or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-store"})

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

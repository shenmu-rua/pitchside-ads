"""Run the desktop transport against a disposable local API. No live tasks, media or keys."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]


class Models:
    def __init__(self, ident):
        self.ident = ident

    def catalog(self):
        return {"board": [{"id": self.ident}], "logo": [{"id": self.ident + "-obb"}], "brand": []}

    def snapshot(self, **fields):
        assert fields["board"] == self.ident
        assert fields["logo"] == self.ident + "-obb"
        return {
            "board": {"id": self.ident},
            "logo": {"id": fields["logo"]},
            "brand": {"enabled": False},
            "device": "cpu",
        }

    def load(self, snapshot):
        import numpy as np

        def mask(image, size):
            return np.ones((size[1], size[0]), dtype=bool)

        def locate(image, size):
            assert image.size == size
            return [{"quad": [10, 8, 56, 8, 56, 34, 10, 34], "score": 0.92}]

        return SimpleNamespace(
            board=SimpleNamespace(task="segment", device="cpu", predict=mask),
            logo=SimpleNamespace(task="obb", device="cpu", predict=locate),
            brand=None,
            verify=lambda: None,
        )


def video(path):
    import cv2
    import numpy as np

    sink = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 48))
    if not sink.isOpened():
        raise RuntimeError("MJPEG writer unavailable")
    try:
        for i in range(21):
            frame = np.full((48, 96, 3), 42 + i, dtype=np.uint8)
            cv2.putText(frame, "TEST", (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1)
            sink.write(frame)
    finally:
        sink.release()


def isolated_fixture(home):
    for key in list(os.environ):
        if key.startswith("PITCHSIDE_FOOTBALL_"):
            del os.environ[key]
    os.environ["PITCHSIDE_HOME"] = str(home)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    shutil.copyfile(ROOT / "pitchside-workspace.yaml", home / "pitchside-workspace.yaml")
    video(home / "fixture.avi")
    fixture = {"test_id": "fixture-" + secrets.token_hex(16)}
    for role, user in [("ISSUER", "issuer"), ("A", "buyer"), ("B", "seller")]:
        key = fixture[user] = secrets.token_urlsafe(32)
        prefix = "PITCHSIDE_FOOTBALL_ACCEPTANCE_" + role + "_"
        os.environ[prefix + "ID"] = user
        os.environ[prefix + "TOKEN_SHA256"] = hashlib.sha256(key.encode()).hexdigest()
    os.environ["PITCHSIDE_FOOTBALL_AUTH_ENABLED"] = "1"
    for role, name in [("ADMIN", "access"), ("READ", "readonly")]:
        os.environ[f"PITCHSIDE_FOOTBALL_{role}_KEY"] = fixture[name] = secrets.token_urlsafe(32)
    return fixture


def check(home: Path, exe: Path):
    fixture = isolated_fixture(home)
    import uvicorn

    from pitchside_api.app import ApiConfig, create_app

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = fixture["port"] = sock.getsockname()[1]
        app = create_app(ApiConfig(port=port, alarm_class="board"))
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                proxy_headers=False,
                log_level="warning",
                access_log=False,
                timeout_graceful_shutdown=8,
            )
        )
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 25
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Test service not ready")
                time.sleep(0.05)
            app.state.football.models = Models(fixture["test_id"])
            env = {k: v for k, v in os.environ.items() if not k.startswith("PITCHSIDE_FOOTBALL_")}
            subprocess.run(
                [str(exe)],
                input=json.dumps(fixture).encode("utf8"),
                cwd=home,
                env=env,
                check=True,
                timeout=100,
            )
            with ZipFile(home / "signed.zip") as bundle:
                assert bundle.testzip() is None
                for file in bundle.namelist():
                    body = bundle.read(file)
                    assert all(
                        fixture[k].encode() not in body
                        for k in ("issuer", "buyer", "seller", "access", "readonly")
                    )
        finally:
            server.should_exit = True
            thread.join(timeout=20)
            if thread.is_alive():
                raise RuntimeError("Test service did not stop")


if __name__ == "__main__":
    name = "check_acceptance.exe" if os.name == "nt" else "check_acceptance"
    executable = ROOT / "apps" / "desktop" / "target" / "debug" / "examples" / name
    if not executable.is_file():
        raise SystemExit("Build the check_acceptance example first.")
    with tempfile.TemporaryDirectory(prefix="pitchside-acceptance-") as tmp:
        check(Path(tmp), executable)
    sys.stdout.write("Local Rust/API acceptance check passed. Synthetic fixture removed.\n")

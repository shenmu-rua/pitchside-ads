"""Opt-in native render check. Only synthetic video in a disposable workspace."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from desktop_live_check import ROOT, Models, video

VIEWS = {
    "import",
    "results",
    "overlay",
    "compare",
    "mask",
    "source",
    "contract",
    "policy",
    "rates",
    "checks",
    "delivery",
    "candidates",
}


def _record(jobs, home):
    example = "test-fixture"
    jobs.models = Models(example)
    path = home / "test.avi"
    video(path)
    with path.open("rb") as source:
        result = jobs.submit_file(
            source,
            filename="test.avi",
            board=example,
            logo=example + "-obb",
            title="合成短片 · 复核联测",
            match_id="FIXTURE-01",
            match_name="测试素材 · 不计入真实比赛",
        )
    key = result["id"]
    # A finished analysis is visible before its automatic PDF and ZIP are ready.
    # Wait for the worker, then freeze the baseline for the read-only check.
    with jobs._changed:
        if not jobs._changed.wait_for(lambda: not jobs._queue and jobs._active is None, timeout=40):
            raise RuntimeError("Automatic export did not finish")
    detail = jobs.get(key, detail=True)
    if detail["export_status"] != "ready" or not detail["exports"]:
        raise RuntimeError("Synthetic report archive is not ready")
    if detail["status"] != "finished" or not detail["report"]["evidence"]:
        raise RuntimeError("Synthetic sample produced no reviewable candidate")
    return key, detail


def _check_images(dest, width, height):
    from PIL import Image, ImageChops

    if {p.name for p in dest.iterdir()} != {f"{name}.png" for name in VIEWS}:
        raise RuntimeError("Capture directory is incomplete or contains extra files")
    sizes = set()
    thumbnails = []
    for name in sorted(VIEWS):
        with Image.open(dest / (name + ".png")) as im:
            im.load()
            sizes.add(im.size)
            if im.format != "PNG" or abs(im.width / im.height - width / height) > 0.01:
                raise RuntimeError(f"Image size mismatch for {name}")
            small = im.convert("L").resize((320, 180))
            lo, hi = small.getextrema()
            if hi - lo < 48 or any(
                ImageChops.difference(small, t).getbbox() is None for t in thumbnails
            ):
                raise RuntimeError(f"Empty or duplicate view at {name}")
            thumbnails.append(small)
    if len(sizes) != 1:
        raise RuntimeError("Window size drifted during capture")


def _capture(exe: Path, job: str, port: int, root: Path, home: Path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PITCHSIDE_")}
    env["PITCHSIDE_API_PORT"] = str(port)
    for mode, width, height in (("regular", 1440, 900), ("compact", 860, 570)):
        dest = root / mode
        subprocess.run(
            [str(exe), "--inspect-ui", job, "200", str(width), str(height), str(dest)],
            check=True,
            cwd=home,
            timeout=95,
            env=env,
        )
        _check_images(dest, width, height)


def run(root: Path, exe: Path, home: Path):
    # Explicitly isolate all service settings before loading the service.
    for name in list(os.environ):
        if name.startswith("PITCHSIDE_FOOTBALL_"):
            del os.environ[name]
    os.environ["PITCHSIDE_HOME"] = str(home)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    shutil.copyfile(ROOT / "pitchside-workspace.yaml", home / "pitchside-workspace.yaml")
    import uvicorn

    from pitchside_api.app import ApiConfig, create_app

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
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
            until = time.monotonic() + 25
            while not server.started:
                if not thread.is_alive() or time.monotonic() > until:
                    raise RuntimeError("Render service not ready")
                time.sleep(0.05)
            jobs = app.state.football
            key, original = _record(jobs, home)
            _capture(exe, key, port, root, home)
            if original != jobs.get(key, detail=True):
                changed = jobs.get(key, detail=True)
                fields = sorted(
                    k for k in original.keys() | changed.keys() if original.get(k) != changed.get(k)
                )
                raise RuntimeError(f"Read-only inspection changed task fields {fields}")
        finally:
            server.should_exit = True
            thread.join(timeout=20)
            if thread.is_alive():
                raise RuntimeError("Render service did not stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_local_directory", type=Path)
    target = parser.parse_args().new_local_directory.absolute()
    if str(target).startswith(("\\\\", "//")):
        parser.error("Use a new local directory")
    name = "pitchside-desktop.exe" if os.name == "nt" else "pitchside-desktop"
    executable = ROOT / "apps" / "desktop" / "target" / "debug" / name
    if not executable.is_file():
        parser.error("Build the desktop application first")
    target.mkdir()
    with tempfile.TemporaryDirectory(prefix="pitchside-render-") as tmp:
        run(target, executable, Path(tmp))
    sys.stdout.write(f"Checked {len(VIEWS)} native views at two sizes. Test service stopped.\n")

"""Exercise the private loopback contract without launching a desktop process."""

import hashlib
import json
import runpy
import struct
from pathlib import Path

import pytest


@pytest.fixture
def service(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    factory = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/review_match.py"))[
        "review_app"
    ]

    def open_client(video=None, digest=None):
        data = {
            "frames": [[0, [[0, [[2, 2], [12, 2], [12, 9], [2, 9]], False]]], [80, []]],
            "video_sha256": digest,
        }
        (tmp_path / "index.json").write_text(json.dumps(data))
        return TestClient(factory(tmp_path, "local", video))

    return open_client


AUTH = {"Authorization": "Bearer local"}


def test_audit_is_bound_to_hit_and_survives_relaunch(service, tmp_path):
    base = "/api/v1/review/"
    with service() as client:
        assert client.get(base + "index.json").status_code == 403
        assert client.post(base + "decision/0/0/1").status_code == 403
        for invalid in ("1/0/1", "0/-1/1", "0/0/3"):
            assert client.post(base + "decision/" + invalid, headers=AUTH).status_code == 400
        assert client.get(base + "play/0", headers=AUTH).status_code == 400
        for action in (1, 2, 0):
            assert client.post(base + f"decision/0/0/{action}", headers=AUTH).is_success
            assert client.get(base + "index.json", headers=AUTH).json()["actions"] == {
                "0-0": action
            }
    with service() as client:
        assert client.get(base + "index.json", headers=AUTH).json()["actions"] == {"0-0": 0}
    rows = list(map(json.loads, next(tmp_path.glob("review-*.jsonl")).read_text().splitlines()))
    assert [(r["before"], r["after"]) for r in rows] == [(0, 1), (1, 2), (2, 0)]


def test_playback_seek_uses_video_pts_and_validates_source(service, tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    video = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG unavailable")
    for n in range(3):
        writer.write(np.full((48, 64, 3), n * 80, np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="digest mismatch"):
        service(video, "bad")
    with service(video, hashlib.sha256(video.read_bytes()).hexdigest()) as client:
        body = client.get("/api/v1/review/play/40", headers=AUTH).content
        stride = 960 * 540 * 4 + 8
        assert [struct.unpack_from("<Q", body, i * stride)[0] for i in range(3)] == [
            40,
            80,
            2**64 - 1,
        ]
        assert len(body) == stride * 2 + 8

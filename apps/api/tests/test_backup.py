"""备份与恢复（D10，FR-DP13）：pitchside-api backup、pitchside-api restore。"""

import hashlib
import sqlite3

import pytest
from PIL import Image

from pitchside_ads.common import paths
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_api.app import main
from pitchside_api.backup import MANIFEST, SUMS, BackupError, create_backup, plan_restore, restore
from pitchside_api.db import DB_FILE, SCHEMA_VERSION, Database, api_dir

DAY = "2026-12-15"


def add_record(db: Database, record_id: str) -> None:
    """写一条历史记录和它的两张图（原图、画好的图），和检测时存的位置一样。"""
    for suffix in (".jpg", ".rendered.jpg"):
        path = api_dir() / "images" / DAY / f"{record_id}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (200, 30, 30)).save(path)
    db.insert_record(
        {
            "id": record_id,
            "created_at": f"{DAY}T10:00:00+08:00",
            "batch_id": None,
            "filename": "cam1.jpg",
            "original_path": f"images/{DAY}/{record_id}.jpg",
            "rendered_path": f"images/{DAY}/{record_id}.rendered.jpg",
            "model_ref": "helmet/train/20261214-100000-aaaa",
            "model_name": "helmet-demo",
            "backend": "demo",
            "thresholds": {"helmet": 0.5, "head": 0.5},
            "alarm_class": "head",
            "detections": [],
            "display_names": {"helmet": "已戴安全帽", "head": "未戴安全帽"},
            "violation": 0,
            "width": 8,
            "height": 8,
        }
    )


@pytest.fixture
def filled(workspace):
    """工作区里有 Web 端的数据库（两条记录、四张图），外加一个写了一半的临时文件。"""
    db = Database(api_dir() / DB_FILE)
    add_record(db, "aaaa000000000001")
    add_record(db, "aaaa000000000002")
    (api_dir() / "images" / DAY / ".half.jpg.123.tmp").write_bytes(b"half")
    return db


@pytest.fixture
def backups(tmp_path):
    """工作区以外的备份目录。"""
    return tmp_path / "backups"


def use_new_workspace(tmp_path, monkeypatch, name="restored"):
    """换到一个新建的空工作区（恢复的目标）。"""
    root = tmp_path / name
    monkeypatch.setenv(paths.ENV_HOME, str(root))
    paths.init_workspace(root)
    return root


def test_backup_has_database_images_and_checksums(filled, backups):
    """备份里有数据库快照、全部图片、清单与哈希；写了一半的临时文件不进备份；没有留下临时目录。"""
    info = create_backup(backups)
    assert info.path.parent == backups and info.path.name.startswith("pitchside-api-")
    assert (info.records, info.images) == (2, 4)
    assert [p.name for p in backups.iterdir()] == [info.path.name], "临时目录应当已经改名"
    manifest = read_json(info.path / MANIFEST)
    assert manifest["schema_version"] == SCHEMA_VERSION and manifest["records"] == 2
    lines = (info.path / SUMS).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    for line in lines:
        digest, rel = line.split("  ")
        assert hashlib.sha256((info.path / rel).read_bytes()).hexdigest() == digest
    assert not list(info.path.rglob(".half*")), "写了一半的临时文件不是数据"
    conn = sqlite3.connect(info.path / DB_FILE)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete", "快照应是单个文件"
    finally:
        conn.close()


def test_backup_is_refused_inside_the_workspace(filled, workspace):
    """备份不能放进工作区：那里的每个位置都要在区域表里登记，而且备份和原件放在一起没有意义。"""
    with pytest.raises(BackupError, match="在工作区里"):
        create_backup(workspace / "backups")
    assert not (workspace / "backups").exists()


def test_backup_needs_a_database(workspace, backups):
    """还没有数据库（pitchside-api 没启动过，或者工作区指错了）时说清楚，不做空备份。"""
    with pytest.raises(BackupError, match="还没有 Web 端的数据库"):
        create_backup(backups)


def test_restore_into_a_new_workspace(filled, backups, tmp_path, monkeypatch):
    """恢复到新工作区：先核对（不动任何文件），加 --yes 后记录与图片都在，内容一模一样。"""
    info = create_backup(backups)
    original = (api_dir() / "images" / DAY / "aaaa000000000001.jpg").read_bytes()
    root = use_new_workspace(tmp_path, monkeypatch)
    plan = plan_restore(info.path)
    assert plan.records == 2 and plan.files[-1] == DB_FILE, "数据库最后放"
    assert not (root / "var" / "api" / DB_FILE).exists(), "核对不改动任何文件"
    restore(plan)
    db = Database(api_dir() / DB_FILE)
    assert db.get_record("aaaa000000000002")["model_name"] == "helmet-demo"
    assert (api_dir() / "images" / DAY / "aaaa000000000001.jpg").read_bytes() == original


def test_restore_never_replaces_an_existing_database(filled, backups):
    """已经有数据库的工作区（包括正在运行服务的那个）拒绝恢复：已有的数据一律不碰。"""
    info = create_backup(backups)
    with pytest.raises(BackupError, match="已经有 Web 端的数据库"):
        plan_restore(info.path)


def test_restore_refuses_a_stale_wal_file(filled, backups, tmp_path, monkeypatch):
    """目标只剩旧的 app.db-wal 时也拒绝：SQLite 会把它套到新恢复的库上。"""
    info = create_backup(backups)
    use_new_workspace(tmp_path, monkeypatch)
    api_dir().mkdir(parents=True, exist_ok=True)
    (api_dir() / f"{DB_FILE}-wal").write_bytes(b"stale")
    with pytest.raises(BackupError, match="已经有 Web 端的数据库"):
        plan_restore(info.path)


def test_restore_refuses_a_tampered_backup(filled, backups, tmp_path, monkeypatch):
    """备份里的文件和清单的哈希对不上：不恢复。"""
    info = create_backup(backups)
    (info.path / "images" / DAY / "aaaa000000000001.jpg").write_bytes(b"changed")
    use_new_workspace(tmp_path, monkeypatch)
    with pytest.raises(BackupError, match="哈希不一致"):
        plan_restore(info.path)


def test_restore_refuses_paths_outside_the_backup(filled, backups, tmp_path, monkeypatch):
    """清单里只能有 app.db 和 images/ 下的路径：../ 之类的一律拒绝，不往别处写。"""
    info = create_backup(backups)
    evil = info.path / SUMS
    evil.write_text(evil.read_text(encoding="utf-8") + "00  ../../evil.txt\n", encoding="utf-8")
    use_new_workspace(tmp_path, monkeypatch)
    with pytest.raises(BackupError, match="不该出现的路径"):
        plan_restore(info.path)


def test_restore_refuses_a_newer_schema(filled, backups, tmp_path, monkeypatch):
    """备份的表结构比程序新：不恢复（和打开数据库时同一条规矩）。"""
    info = create_backup(backups)
    manifest = read_json(info.path / MANIFEST)
    write_json(info.path / MANIFEST, {**manifest, "schema_version": SCHEMA_VERSION + 1})
    use_new_workspace(tmp_path, monkeypatch)
    with pytest.raises(BackupError, match="表结构版本"):
        plan_restore(info.path)


def test_backup_while_the_service_is_running(stub_model, client, image_bytes, backups):
    """服务运行中（刚检测完一张图）也能备份，备份里有这条记录和它的图。"""
    response = client.post("/api/v1/detections", files={"file": ("a.jpg", image_bytes())})
    assert response.status_code == 201
    info = create_backup(backups)
    assert info.records == 1 and info.images == 2


def test_cli_restore_is_a_dry_run_by_default(filled, backups, tmp_path, monkeypatch):
    """pitchside-api restore 不加 --yes 只核对；加了才恢复。backup 与 restore 出错时退出码 1。"""
    assert main(["backup", "-o", str(backups)]) == 0
    source = next(backups.iterdir())
    assert main(["restore", str(source)]) == 1, "当前工作区已经有数据库"
    root = use_new_workspace(tmp_path, monkeypatch)
    assert main(["restore", str(source)]) == 0
    assert not (root / "var" / "api" / DB_FILE).exists()
    assert main(["restore", str(source), "--yes"]) == 0
    assert (root / "var" / "api" / DB_FILE).is_file()

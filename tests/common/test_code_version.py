"""运行记录里的代码版本（D10，ADR 0034）：在镜像里以构建时写入的提交号与锁文件为准。"""

import hashlib

from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.run import ENV_CODE_COMMIT, ENV_CODE_LOCK, start_run


def code_of_a_run() -> dict:
    with start_run("demo", command="pitchside demo") as run:
        pass
    return read_json(run.dir / "run.json")["code"]


def test_build_commit_wins_over_git(workspace, monkeypatch):
    """设置了 PITCHSIDE_CODE_COMMIT：提交号就是它；镜像里看不出有没有未提交的改动，dirty 记为 None。"""
    monkeypatch.setenv(ENV_CODE_COMMIT, "abc1234")
    code = code_of_a_run()
    assert code["git_commit"] == "abc1234"
    assert code["dirty"] is None
    assert set(code) == {"git_commit", "dirty", "lock"}, "run.json 的 code 仍然只有三个键"


def test_build_lock_wins_over_workspace_lock(workspace, tmp_path, monkeypatch):
    """设置了 PITCHSIDE_CODE_LOCK：记录的是随镜像的锁文件，不是工作区里的（工作区里的那份不是正在运行的代码）。"""
    (workspace / "uv.lock").write_text("workspace lock", encoding="utf-8")
    image_lock = tmp_path / "image" / "uv.lock"
    image_lock.parent.mkdir()
    image_lock.write_text("image lock", encoding="utf-8")
    monkeypatch.setenv(ENV_CODE_LOCK, str(image_lock))
    expected = "sha256:" + hashlib.sha256(b"image lock").hexdigest()
    assert code_of_a_run()["lock"] == expected


def test_without_build_info_nothing_changes(workspace, monkeypatch):
    """两个变量都没设置（或者为空）：照旧读工作区里的 uv.lock。"""
    monkeypatch.delenv(ENV_CODE_LOCK, raising=False)
    monkeypatch.setenv(ENV_CODE_COMMIT, "")
    (workspace / "uv.lock").write_text("workspace lock", encoding="utf-8")
    expected = "sha256:" + hashlib.sha256(b"workspace lock").hexdigest()
    assert code_of_a_run()["lock"] == expected


def test_missing_build_lock_is_recorded_as_none(workspace, tmp_path, monkeypatch):
    """PITCHSIDE_CODE_LOCK 指向的文件不存在：记为 None，不拿工作区里的锁文件冒充。"""
    (workspace / "uv.lock").write_text("workspace lock", encoding="utf-8")
    monkeypatch.setenv(ENV_CODE_LOCK, str(tmp_path / "missing.lock"))
    assert code_of_a_run()["lock"] is None

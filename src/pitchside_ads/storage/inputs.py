"""独立保存一份可重建的逐字节训练输入，历史实验与缓存原地保留。"""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from pitchside_ads.common.fileio import atomic_write_bytes, read_json
from pitchside_ads.common.paths import area_dir, get_workspace, processed_dir, protected_reason
from pitchside_ads.reset import history, trash
from pitchside_ads.reset.maintenance import MaintenanceError, checked, exclusive, require, workspace
from pitchside_ads.reset.plan import Plan, PlanItem
from pitchside_ads.storage.inventory import (
    HEX,
    MAX_FILES,
    MAX_MANIFEST,
    MIB,
    archive_folder,
    canonical,
    capacity,
    checked_ids,
    data_folder,
    digest,
    inventory,
    is_image,
    metadata,
    registration,
    split_ref,
)


@contextmanager
def _errors():
    try:
        yield
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise MaintenanceError(f"归档文件、资料或权限核验失败（{type(exc).__name__}）") from exc


def _rows(data):
    dataset, version = split_ref(data["dataset"])
    base = processed_dir(dataset) / version / "export" / "yolo"
    for rid, entry in data["runs"].items():
        for name, info in entry["files"].items():
            yield data_folder(dataset, rid) / name, base / name, info


def _objects(data):
    return {info["sha256"]: (source, info["bytes"]) for _, source, info in _rows(data)}


def _check(file, info, *, published=False):
    found = metadata(file, shared=published)
    require(
        found["sha256"] == info["sha256"] and found["bytes"] == info["bytes"],
        f"文件内容与清单不符 {file.name}",
    )


def _summary(data, token):
    objects = _objects(data)
    total = sum(info["bytes"] for _, _, info in _rows(data))
    unique = sum(size for _, size in objects.values())
    count = sum(len(run["files"]) for run in data["runs"].values())
    return {
        "dataset": data["dataset"],
        "runs": sorted(data["runs"]),
        "sha256": token,
        "files": count,
        "objects": len(objects),
        "input_bytes": total,
        "unique_bytes": unique,
        "estimated_savings_bytes": total - unique,
    }


def _load(token):
    folder = archive_folder(token)
    checked(folder)
    manifest = folder / "manifest.json"
    require(checked(manifest).st_size <= MAX_MANIFEST, "清单超出限额")
    data = read_json(manifest)
    require(
        digest(data) == token
        and manifest.read_bytes() == canonical(data)
        and data["schema"] == "training-inputs-v1",
        "归档清单摘要不匹配",
    )
    split_ref(data["dataset"])
    checked_ids(list(data["runs"]))
    first = None
    count = 0
    for run in data["runs"].values():
        files = run["files"]
        count += len(files)
        require(
            files and count <= MAX_FILES and (first is None or files.keys() == first),
            "归档图片清单缺失、超限或不一致",
        )
        first = files.keys()
        require(len({name.casefold() for name in files}) == len(files), "路径发生大小写冲突")
        for name, info in files.items():
            require(
                is_image(name)
                and HEX.fullmatch(info["sha256"])
                and type(info["bytes"]) is int
                and info["bytes"] > 0
                and type(info["mtime_ns"]) is int
                and type(info["mode"]) is int
                and 0 <= info["mode"] <= 0o777
                and info["mode"] & stat.S_IWUSR,
                "归档清单路径、权限或摘要异常",
            )
    objects = folder / "objects"
    checked(objects)
    expected = _objects(data)
    require(
        {p.name for p in folder.iterdir()} == {"objects", "manifest.json"}
        and {p.name for p in objects.iterdir()} == expected.keys(),
        "归档对象出现缺失或多余文件",
    )
    for key, (_, size) in expected.items():
        _check(objects / key, {"sha256": key, "bytes": size})
    return data


def verify(token: str):
    """只读核验，不需要原数据、训练运行或模型。"""
    with _errors():
        workspace()
        data = _load(token)
        return {**_summary(data, token), "verified": True}


def _copy(source, target, sha, size):
    require(checked(target, missing=True) is None, "拒绝覆盖目标")
    with source.open("rb") as src, target.open("xb") as dst:
        remaining = size
        while remaining:
            block = src.read(min(MIB, remaining))
            require(block, "复制期间源文件被截断")
            dst.write(block)
            remaining -= len(block)
        require(not src.read(1), "复制期间源文件增长")
        dst.flush()
        os.fsync(dst.fileno())
    _check(target, {"sha256": sha, "bytes": size})


def _sync(folder):
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _seal(data, token):
    folder = archive_folder(token)
    require(checked(folder, missing=True) is None, "已存在同一归档，拒绝覆盖")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".input-") as temp:
        staged = Path(temp) / "archive"
        objects = staged / "objects"
        objects.mkdir(parents=True)
        for sha, (source, size) in _objects(data).items():
            checked(source, shared=True)
            _copy(source, objects / sha, sha, size)
        atomic_write_bytes(staged / "manifest.json", canonical(data))
        _sync(objects)
        _sync(staged)
        require(checked(folder, missing=True) is None, "归档目录已被占用")
        staged.rename(folder)
        _sync(folder.parent)
    require(_load(token) == data, "独立归档与候选清单不一致")
    history.record("input-archive-sealed", **_summary(data, token))


def _move(data, token):
    root = get_workspace()
    dataset, _ = split_ref(data["dataset"])
    rows = list(_rows(data))
    items = tuple(
        PlanItem("runs", file.relative_to(root).as_posix(), 1, info["bytes"])
        for file, _, info in rows
    )
    plan = Plan(f"dataset:{dataset}", items)
    batch = trash.create_batch(plan, command=f"pitchside storage archive --apply {token}")
    history.record("input-archive-moving", sha256=token, trash_id=batch.id)
    for i, ((file, _, info), item) in enumerate(zip(rows, items, strict=True), 1):
        require(
            not protected_reason(file) and metadata(file, inspect_streams=True) == info,
            "训练副本发生变化，保留回收批次",
        )
        target = batch.stored(item.rel)
        require(checked(target, missing=True) is None, "回收批次包含冲突")
        target.parent.mkdir(parents=True, exist_ok=True)
        checked(target.parent)
        trash.move_entry(file, target)
        batch.mark(item.rel, trash.ItemState.MOVED)
        # 系统恢复流程以磁盘为准。分批更新状态避免逐项重写数千行清单。
        if i % 128 == 0:
            batch.save()
    batch.set_status(trash.BatchStatus.DONE)
    batch.save()
    return batch


def _release(data, token, batch):
    """只释放本次批次的已核对 PNG。绝不全局清空回收区或递归删除文件。"""
    root = get_workspace()
    folder = archive_folder(token)
    require(_load(token) == data, "归档变化，保留回收批次")
    for file, source, info in _rows(data):
        rel = file.relative_to(root).as_posix()
        stored = batch.stored(rel)
        require(
            checked(file, missing=True) is None and not protected_reason(file),
            "原位置已被占用，保留回收批次",
        )
        _check(source, info, published=True)
        _check(folder / "objects" / info["sha256"], info)
        require(metadata(stored, inspect_streams=True) == info, "回收文件出现变化，保留回收批次")
        # 只在独立归档及发布原件均核对后丢弃回收区的同字节冗余副本。
        stored.unlink()
    batch.discard()


def archive(ref: str, ids, *, apply: str | None = None, details=False):
    """默认预览。明确传入预览摘要才建立独立归档及回收已核实的冗余 PNG。"""
    with _errors(), exclusive() if apply is not None else nullcontext():
        data = inventory(ref, ids)
        token = digest(data)
        summary = _summary(data, token)
        folder = archive_folder(token)
        require(checked(folder, missing=True) is None, "已存在同一归档，请先核对现有归档")
        overhead = 4 * len(canonical(data)) + 8192 * summary["files"]
        space = capacity(get_workspace(), summary["unique_bytes"] + overhead)
        report = {**summary, **space, "applied": False}
        if details:
            report["manifest"] = data
        if apply is None:
            return report
        require(type(apply) is str and apply == token, "必须使用当前预览的完整清单摘要")
        require(not space["shortfall_bytes"], "空间不足，无法先保存独立恢复来源")
        _seal(data, token)
        try:
            require(inventory(ref, ids) == data, "归档期间资料变化，停止回收")
            batch = _move(data, token)
            _release(data, token, batch)
        except BaseException as exc:
            history.record("input-archive-interrupted", sha256=token, error=type(exc).__name__)
            if isinstance(exc, Exception):
                raise MaintenanceError(
                    "独立归档已保留，输入回收中断",
                    hint=f"先核对回收批次，再执行 pitchside storage restore {token} 预检",
                ) from exc
            raise
        history.record("input-archive-complete", sha256=token, trash_id=batch.id)
        return {**report, "applied": True, "trash_id": batch.id}


def _restore_one(obj, file, info, staging):
    checked(file.parent)
    checked(obj)
    staged = staging / "copy"
    _copy(obj, staged, info["sha256"], info["bytes"])
    staged.chmod(info["mode"])
    os.utime(staged, ns=(info["mtime_ns"], info["mtime_ns"]))
    require(metadata(staged) == info, "恢复副本字节或元数据不符")
    require(checked(file, missing=True) is None and not protected_reason(file), "原位置已被占用")
    if os.name == "nt":
        # Windows rename 在目标已存在时失败。POSIX 的 rename 可覆盖，改用排他建立临时副本的目录项。
        staged.rename(file)
    else:
        file.hardlink_to(staged)
        staged.unlink()
    _sync(file.parent)
    require(metadata(file) == info, "恢复文件校验失败")


def restore(token: str, *, apply: bool = False):
    """恢复只使用独立归档，每份副本都重新分配空间。已有相同文件跳过，不覆盖冲突。"""
    with _errors(), exclusive() if apply is True else nullcontext():
        root = workspace()
        data = _load(token)
        for rid, record in data["runs"].items():
            registered = registration(
                data["dataset"], rid, data["fingerprints"]["dataset"], restore=True
            )
            require(registered["run_sha256"] == record["run_sha256"], "原实验身份已变化，拒绝写入")
        pending = []
        for file, _, info in _rows(data):
            checked(file.parent)
            require(not protected_reason(file), "恢复路径受到保护")
            if checked(file, missing=True) is not None:
                require(metadata(file) == info, "原位置有不同内容，拒绝覆盖")
            else:
                pending.append((file, info))
        needed = sum(info["bytes"] + 4096 for _, info in pending)
        space = capacity(root, needed)
        report = {**_summary(data, token), **space, "restore_files": len(pending), "applied": False}
        if apply is True and pending:
            require(not space["shortfall_bytes"], "空间不足，不能恢复全部独立输入")
            objects = archive_folder(token) / "objects"
            history.record("input-restore-start", sha256=token, files=len(pending))
            with TemporaryDirectory(dir=area_dir(".pitchside"), prefix=".restore-") as tmp:
                for file, info in pending:
                    _restore_one(objects / info["sha256"], file, info, Path(tmp))
            history.record("input-restore-complete", sha256=token, files=len(pending))
            report["applied"] = True
        return report

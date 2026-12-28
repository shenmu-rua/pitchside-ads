"""显式运行清单，锁定成功运行和同一份 YOLO 发布版本。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path

from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import check_name, is_run_id
from pitchside_ads.common.paths import (
    AREAS,
    area_dir,
    get_workspace,
    processed_dir,
    protected_reason,
    run_dir,
)
from pitchside_ads.data.core.version import load_version, verify_version
from pitchside_ads.reset.maintenance import checked, require, workspace

MIB = 1024**2
MAX_FILES = 100000
MAX_MANIFEST = 64 * MIB
HEX = re.compile(r"[a-f0-9]{64}")
PARTS = ("train", "val", "test")
PNG = b"\x89PNG\r\n\x1a\n"


def canonical(data):
    return (
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
    )


def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def capacity(folder: Path, needed: int, reserve: int = 64 * MIB):
    require(
        type(needed) is int and needed >= 0 and type(reserve) is int and reserve >= 0,
        "空间参数错误",
    )
    available = shutil.disk_usage(folder).free
    return {
        "available_bytes": available,
        "required_bytes": needed,
        "reserve_bytes": reserve,
        "shortfall_bytes": max(0, needed + reserve - available),
    }


def split_ref(ref):
    dataset, _, version = ref.partition("@")
    check_name(dataset, "数据集名")
    require(re.fullmatch("[0-9a-f]{12}", version), "必须指定数据集和完整十二位版本编号")
    return dataset, version


def checked_ids(ids):
    require(
        isinstance(ids, (tuple, list))
        and 2 <= len(ids) <= 256
        and all(type(i) is str and i.isascii() and is_run_id(i) for i in ids)
        and len(set(ids)) == len(ids),
        "需要至少两个不同的完整训练运行编号",
    )
    return sorted(ids)


def files_below(base, *, shared=False):
    checked(base)
    pending = [base]
    count = 0
    while pending:
        for file in sorted(pending.pop().iterdir()):
            count += 1
            require(count <= 4 * MAX_FILES, "目录条目超限")
            info = checked(file, shared=shared)
            if stat.S_ISDIR(info.st_mode):
                pending.append(file)
            else:
                yield file, info


def data_folder(dataset, rid):
    return run_dir("train", rid, dataset) / "data"


def is_image(name):
    parts = name.split("/")
    return (
        len(parts) >= 3
        and parts[0] in PARTS
        and parts[1] == "images"
        and parts[-1].lower().endswith(".png")
        and all(
            p not in {"", ".", ".."}
            and p.rstrip(". ") == p
            and not any(c in p for c in "\\:\r\n\x00")
            and not Path(p).is_reserved()
            for p in parts
        )
    )


def _check_no_extra_streams(path):
    # 恢复包只承诺逐字节的普通文件，不能丢失原文件的扩展流或扩展属性。
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Stream(ctypes.Structure):
            _fields_ = [("size", ctypes.c_longlong), ("name", ctypes.c_wchar * 296)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        first = kernel.FindFirstStreamW
        first.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(Stream), wintypes.DWORD]
        first.restype = wintypes.HANDLE
        following = kernel.FindNextStreamW
        following.argtypes = [wintypes.HANDLE, ctypes.POINTER(Stream)]
        following.restype = wintypes.BOOL
        close = kernel.FindClose
        close.argtypes = [wintypes.HANDLE]
        found = Stream()
        handle = first(str(path), 0, ctypes.byref(found), 0)
        require(handle not in (None, wintypes.HANDLE(-1).value), "无法确认训练文件是否有额外数据流")
        try:
            require(
                found.name == "::$DATA"
                and not following(handle, ctypes.byref(found))
                and ctypes.get_last_error() == 38,
                "训练文件含额外数据流或无法核对",
            )
        finally:
            close(handle)
    elif hasattr(os, "listxattr"):
        require(not os.listxattr(path, follow_symlinks=False), "训练文件含扩展属性，停止归档")


def metadata(file, *, shared=False, inspect_streams=False):
    initial = checked(file, shared=shared)
    require(stat.S_ISREG(initial.st_mode), "需要普通文件")
    if inspect_streams:
        _check_no_extra_streams(file)
        require(
            initial.st_mode & stat.S_IWUSR and not initial.st_mode & 0o7000,
            "只处理普通可写训练副本",
        )
        require(
            not (getattr(initial, "st_file_attributes", 0) & ~0xA0),
            "训练文件带有特殊属性，停止归档",
        )
    sha = hash_file(file)
    final = checked(file, shared=shared)
    require(
        os.path.samestat(initial, final)
        and initial.st_size == final.st_size
        and initial.st_mtime_ns == final.st_mtime_ns
        and initial.st_mode == final.st_mode,
        "文件读取过程中发生变化",
    )
    return {
        "bytes": initial.st_size,
        "sha256": sha,
        "mtime_ns": initial.st_mtime_ns,
        "mode": stat.S_IMODE(initial.st_mode),
    }


def registration(ref, rid, fp, *, restore=False):
    dataset, _ = split_ref(ref)
    folder = data_folder(dataset, rid).parent
    root = get_workspace()
    require(AREAS["runs"].cleanable and not protected_reason(folder), "运行目录受到保护")
    record, card = folder / "run.json", folder / "model.json"
    for file in (record, card):
        require(checked(file).st_size <= 16 * MIB, "运行记录过大")
    run, model = read_json(record), read_json(card)
    key = folder.relative_to(root / "runs").as_posix()
    require(
        run.get("status") == "succeeded"
        and run.get("stage") == "train"
        and run.get("dataset") == dataset
        and run.get("run_id") == rid
        and run.get("ref") == key
        and run["inputs"]["dataset"] == ref
        and run["inputs"]["dataset_fp"] == fp
        and model["ref"] == key
        and model["dataset"] == ref
        and model["dataset_fp"] == fp
        and model.get("simulated") is False,
        "运行未成功、属于模拟实验或版本关联不一致",
    )
    require(restore or model.get("aliases") == [], "别名指向的模型受到保护")
    return {"run_sha256": hash_file(record), "card_sha256": hash_file(card)}


def publication(ref):
    dataset, version = split_ref(ref)
    folder = processed_dir(dataset) / version
    # 在调用平台的深度指纹核验前先拒绝链接。发布图片可能与原料共享只读硬链接。
    checked(folder)
    for path, info in files_below(folder, shared=True):
        if path.parent == folder:
            require(info.st_size <= MAX_MANIFEST, "版本元数据过大")
    record = load_version(dataset, version)
    require(
        record.info["export"]["data_yaml"] == "export/yolo/data.yaml"
        and record.info.get("pipeline_version", 0) >= 3,
        "仅支持锁定的 v3 YOLO 发布版本",
    )
    require(not verify_version(record, deep=True), "发布版本深度核对未通过")
    base = folder / "export" / "yolo"
    assignments = record.split().assignment
    expected = {
        f"{part}/images/{name}"
        for name, part in assignments.items()
        if name.lower().endswith(".png")
    }
    require(
        expected and len(expected) <= MAX_FILES and all(is_image(rel) for rel in expected),
        "没有合法的 PNG 样本",
    )
    files = {}
    for file, _ in files_below(base, shared=True):
        rel = file.relative_to(base).as_posix()
        if is_image(rel):
            require(rel in expected, "发现未登记的发布图像")
            with file.open("rb") as stream:
                require(stream.read(8) == PNG, "PNG 文件头不一致")
            files[rel] = metadata(file, shared=True)
    require(
        files.keys() == expected and len({n.casefold() for n in files}) == len(files),
        "发布图片缺失或存在大小写冲突",
    )
    return record.info["fingerprints"], files


def inventory(ref, ids):
    workspace()
    dataset, _ = split_ref(ref)
    ids = checked_ids(ids)
    fingerprints, published = publication(ref)
    require(len(ids) * len(published) <= MAX_FILES, "本次输入副本数超上限")
    runs = {}
    for rid in ids:
        registered = registration(ref, rid, fingerprints["dataset"])
        base = data_folder(dataset, rid)
        selected = {}
        for file, _ in files_below(base):
            rel = file.relative_to(base).as_posix()
            if not is_image(rel):
                continue
            require(rel in published, "训练副本含未知 PNG，停止归档")
            info = metadata(file, inspect_streams=True)
            require(
                info["sha256"] == published[rel]["sha256"]
                and info["bytes"] == published[rel]["bytes"],
                f"训练副本已变动 {rid}/{rel}",
            )
            selected[rel] = info
        require(selected.keys() == published.keys(), "已有缺失图片，不能执行完整归档")
        runs[rid] = {**registered, "files": selected}
    data = {
        "schema": "training-inputs-v1",
        "dataset": ref,
        "fingerprints": fingerprints,
        "runs": runs,
    }
    require(len(canonical(data)) <= MAX_MANIFEST, "文件清单过大")
    return data


def archive_folder(token):
    require(type(token) is str and HEX.fullmatch(token), "请提供完整的清单 SHA-256")
    return area_dir(".pitchside") / "input-archives" / token[:24]

"""批量检测（FR-W5）：收下一批图，立即返回任务编号，后台一个线程按顺序检测。

- 收下：多张图，或者一个 zip（最多 500 张 jpg、png）。zip 不解压到磁盘：逐个读出成员的内容，按序号存进临时目录，
  从不用成员的名字拼路径（防止路径穿越），每个成员读多少有上限（防止压缩炸弹）；非图片的成员跳过并计数；
- 收下时就能判断的问题（单张超过 10 MB、zip 里读不出来）直接记为失败，其余照常；
- 后台只有一个工作线程：检测本来就经过检测器串行，多开线程只会抢同一把锁；排队的任务有上限；
- 每张图调用和单图接口相同的 detect_and_record，各写一条历史记录，标明所属任务；坏图只记为失败，其余继续；
- 临时目录在系统的临时目录里（不在工作区）：后端重启时没做完的任务标为失败（可以重新提交），临时文件交给系统清理。
"""

from __future__ import annotations

import contextlib
import logging
import queue
import shutil
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from fastapi import UploadFile

from pitchside_ads.common.errors import PitchsideError
from pitchside_api.config import MAX_BATCH_IMAGES, MAX_IMAGE_BYTES, MAX_QUEUED_BATCHES, MB
from pitchside_api.errors import ApiError
from pitchside_api.records import detect_and_record, now
from pitchside_api.schemas import BatchCreated, BatchItem, BatchStatus
from pitchside_api.state import AppState
from pitchside_api.storage import display_name, new_id

logger = logging.getLogger(__name__)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
TOO_LARGE = f"超过 {MAX_IMAGE_BYTES // MB} MB 的上限"
INTERRUPTED = "后端重启，任务中断：请重新提交这一批"


@dataclass(frozen=True)
class Staged:
    """收下的一张图：显示名，临时文件（有问题时为 None），收下时发现的问题。"""

    filename: str
    path: Path | None
    error: str | None = None


def _zip_name(info: zipfile.ZipInfo) -> str:
    """zip 成员的名字。Windows 自带的压缩没有标明 UTF-8 时，中文名是按 GBK 存的，Python 会按 cp437 读成乱码。"""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("gbk")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def _hidden(name: str) -> bool:
    """macOS 打包时附带的 __MACOSX/、._xxx，以及 .DS_Store 这样的隐藏文件。.. 不算隐藏（它只是名字的一部分）。"""
    parts = [p for p in PurePosixPath(name).parts if p not in (".", "..")]
    return any(part.startswith(".") or part == "__MACOSX" for part in parts)


def _read_limited(source: BinaryIO) -> bytes | None:
    """最多读 10 MB 多一个字节；超过上限时返回 None。"""
    data = source.read(MAX_IMAGE_BYTES + 1)
    return None if len(data) > MAX_IMAGE_BYTES else data


def _too_many(count: int) -> ApiError:
    return ApiError(
        413,
        f"一次最多检测 {MAX_BATCH_IMAGES} 张，这次有 {count} 张",
        hint=f"分成几批提交，每批不超过 {MAX_BATCH_IMAGES} 张",
    )


def stage_uploads(files: list[UploadFile], folder: Path) -> tuple[list[Staged], int]:
    """把上传的东西放进临时目录 folder，返回（每张图，跳过的非图片文件个数）。

    Raises:
        ApiError: 没有文件、zip 和图片混着传、zip 坏了或里面没有图片（400）；超过 500 张（413）。
    """
    if not files:
        raise ApiError(400, "没有收到文件", hint="选择多张图片，或者一个 zip")
    zips = [f for f in files if (f.filename or "").lower().endswith(".zip")]
    if zips and len(files) > 1:
        raise ApiError(400, "zip 只能单独上传", hint="要么选多张图片，要么只选一个 zip")
    if zips:
        return _stage_zip(zips[0], folder)
    if len(files) > MAX_BATCH_IMAGES:
        raise _too_many(len(files))
    staged = []
    for index, upload in enumerate(files):
        name = display_name(upload.filename)
        data = _read_limited(upload.file)
        if data is None:
            staged.append(Staged(name, None, TOO_LARGE))
            continue
        path = folder / f"{index:04d}"
        path.write_bytes(data)  # 系统临时目录里的中间文件，任务结束就删，不在工作区里
        staged.append(Staged(name, path))
    return staged, 0


def _stage_zip(upload: UploadFile, folder: Path) -> tuple[list[Staged], int]:
    try:
        archive = zipfile.ZipFile(upload.file)
    except zipfile.BadZipFile as exc:
        raise ApiError(
            400, "不是有效的 zip 文件", hint="重新压缩后再上传，或者直接选多张图片"
        ) from exc
    with archive:
        members = [i for i in archive.infolist() if not i.is_dir() and not _hidden(_zip_name(i))]
        images = sorted(
            (i for i in members if PurePosixPath(_zip_name(i)).suffix.lower() in IMAGE_SUFFIXES),
            key=_zip_name,
        )
        if not images:
            raise ApiError(400, "zip 里没有 jpg、png 图片", hint="检查压缩包的内容")
        if len(images) > MAX_BATCH_IMAGES:
            raise _too_many(len(images))
        staged = []
        for index, info in enumerate(images):
            name = display_name(_zip_name(info), keep_dirs=True)
            if info.file_size > MAX_IMAGE_BYTES:
                staged.append(Staged(name, None, TOO_LARGE))
                continue
            try:
                with archive.open(info) as source:
                    data = _read_limited(
                        source
                    )  # 不信 zip 头里写的大小：实际读出来的也不许超过上限
            except (
                RuntimeError,
                NotImplementedError,
                OSError,
                zipfile.BadZipFile,
                EOFError,
            ) as exc:
                logger.info("zip 成员 %s 读不出来：%s", name, exc)
                staged.append(
                    Staged(name, None, "zip 里的这个文件读不出来（加密、损坏或不支持的压缩方式）")
                )
                continue
            if data is None:
                staged.append(Staged(name, None, TOO_LARGE))
                continue
            path = folder / f"{index:04d}"
            path.write_bytes(data)
            staged.append(Staged(name, path))
    return staged, len(members) - len(images)


@dataclass(frozen=True)
class Job:
    """排队中的一个批量任务。"""

    batch_id: str
    folder: Path
    items: list[Staged]


class BatchRunner:
    """批量任务：一个有上限的队列，一个工作线程。"""

    def __init__(self, state: AppState) -> None:
        self.state = state
        self.jobs: queue.Queue[Job | None] = queue.Queue(maxsize=MAX_QUEUED_BATCHES)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="pitchside-api-batches", daemon=True)

    def start(self) -> None:
        """启动前先把上次没做完的任务标为失败，再开工作线程。"""
        interrupted = self.state.db.fail_unfinished(INTERRUPTED)
        if interrupted:
            logger.warning(
                "上次关闭时有 %d 个批量任务没做完，已标为失败，可以重新提交", interrupted
            )
        self.thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """要求停下：正在检测的那张做完就退出；没做的留到下次启动时标为失败。"""
        self.stopping.set()
        with contextlib.suppress(queue.Full):
            self.jobs.put_nowait(None)  # 叫醒正在等任务的线程，不用等它下一次超时
        if self.thread.is_alive():
            self.thread.join(timeout)

    def submit(self, files: list[UploadFile]) -> BatchCreated:
        """收下一批图并排队。

        Raises:
            ApiError: 还没有可用的模型、排队的任务太多（503），以及 stage_uploads 的问题。
        """
        if self.state.detector.model is None:
            raise ApiError(503, "还没有可用的模型", hint="先在“模型”页选好模型")
        folder = Path(tempfile.mkdtemp(prefix="pitchside-api-batch-"))
        try:
            items, skipped = stage_uploads(files, folder)
            batch_id = new_id()
            self.state.db.create_batch(
                batch_id,
                now().isoformat(timespec="seconds"),
                [(s.filename, s.error) for s in items],
            )
            try:
                self.jobs.put_nowait(Job(batch_id, folder, items))
            except queue.Full:
                self.state.db.fail_unfinished("排队的任务太多，没有开始", batch_id)
                raise ApiError(
                    503,
                    f"已经有 {MAX_QUEUED_BATCHES} 个批量任务在排队",
                    hint="等前面的任务做完再提交",
                ) from None
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        logger.info("批量任务 %s：%d 张，跳过 %d 个非图片文件", batch_id, len(items), skipped)
        return BatchCreated(id=batch_id, total=len(items), skipped=skipped)

    def status(self, batch_id: str) -> BatchStatus:
        """任务的进度和结果。

        Raises:
            ApiError: 没有这个任务（404）。
        """
        found = self.state.db.get_batch(batch_id)
        if found is None:
            raise ApiError(404, f"没有编号为 {batch_id} 的批量任务", hint="重新提交这一批图片")
        batch, items = found
        return BatchStatus(
            id=batch["id"],
            created_at=batch["created_at"],
            total=batch["total"],
            done=batch["done"],
            failed=batch["failed"],
            status=batch["status"],
            items=[
                BatchItem(
                    index=i["idx"],
                    filename=i["filename"],
                    status=i["status"],
                    record_id=i["record_id"],
                    violation=None if i["violation"] is None else bool(i["violation"]),
                    error=i["error"],
                )
                for i in items
            ],
        )

    def _loop(self) -> None:
        while not self.stopping.is_set():
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                continue
            try:
                self._run(job)
            except Exception:  # 程序缺陷：记下堆栈，任务标为失败，线程继续处理下一个任务
                logger.exception("批量任务 %s 出错", job.batch_id)
                self.state.db.fail_unfinished("任务出错，没有做完：请重新提交", job.batch_id)
            finally:
                shutil.rmtree(job.folder, ignore_errors=True)

    def _run(self, job: Job) -> None:
        db = self.state.db
        db.set_batch_status(job.batch_id, "running")
        for index, item in enumerate(job.items):
            if self.stopping.is_set():
                return  # 剩下的留着，下次启动时标为失败
            if item.path is None:
                continue  # 收下时就记为失败了
            try:
                detect_and_record(
                    self.state,
                    item.path.read_bytes(),
                    item.filename,
                    batch_id=job.batch_id,
                    item=index,
                )
            except (ApiError, PitchsideError) as exc:
                db.fail_item(job.batch_id, index, exc.message)
            except Exception as exc:  # 一张图出了意外，不影响其余的图
                logger.exception("批量任务 %s 第 %d 张出错", job.batch_id, index)
                db.fail_item(job.batch_id, index, f"检测出错：{type(exc).__name__}")
        db.set_batch_status(job.batch_id, "finished")

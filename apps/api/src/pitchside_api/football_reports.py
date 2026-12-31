"""足球业务库中的版本、复核、证据和可独立验证的本机报告。"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.export import check_portable
from pitchside_ads.football.exposure import Candidate, Observation, Rate, Review, Rules
from pitchside_ads.football.registry import STAGES
from pitchside_api.config import MB
from pitchside_api.errors import ApiError
from pitchside_api.football_acceptance import AcceptanceService
from pitchside_api.football_inputs import job_dir, local, regular, source_file, verified
from pitchside_api.football_services import analysis_draft
from pitchside_api.football_store import (
    FootballStore,
    StoreConflict,
    StoreError,
    StoreNotFound,
    _audit,
    _job,
    _json,
    _now,
    _safe,
)

MAX_MANIFEST = 64 * MB
MAX_REPORT = 56 * MB
_ARCHIVE = re.compile(r"r[1-9][0-9]{0,18}-[a-f0-9]{16}\.zip")
_INDEX = (
    "source_sha256",
    "frames_sha256",
    "calibrated",
    "coverage_complete",
    "evidence_complete",
    "observed_ms",
    "board_visible_ms",
    "board_visible_seconds",
    "board_visible_frames",
    "known_ms",
    "unknown_ms",
    "brand_count",
    "gap_ms",
    "gaps",
    "missing_evidence_frames",
)


def _page(limit, offset, maximum):
    if (
        type(limit) is not int
        or not 1 <= limit <= maximum
        or type(offset) is not int
        or not 0 <= offset < 2**63
    ):
        raise ApiError(400, f"每页条数须为 1 到 {maximum}，偏移须为非负整数")


def brief(row: dict) -> dict:
    row["summary"] = {k: row["summary"][k] for k in _INDEX if k in row["summary"]}
    return row


def _portable(value):
    try:
        check_portable(value)
    except (ValueError, ConfigError):
        raise ApiError(400, "文本不得携带路径、地址、凭据或控制字符") from None


def text(value, maximum=200):
    if type(value) is not str or not value.strip() or len(value) > maximum:
        raise ApiError(400, f"必填文字应为 1 到 {maximum} 个字符")
    _portable(value)
    return _safe(value.strip())


def _fields(data: dict) -> dict:
    if type(data) is not dict or len(data) > 20:
        raise ApiError(400, "请提供有效的规则、费率或复核字段")
    for value in data.values():
        if isinstance(value, str):
            if len(value) > 512:
                raise ApiError(400, "规则、费率或复核文字过长")
            _portable(value)
            _safe(value)
        elif value is not None and (
            type(value) not in (int, float, bool) or not abs(value) <= 2**53
        ):
            raise ApiError(400, "请提供有限数值或文本")
    return data


def pricing(rules, rates) -> tuple[Rules, list[Rate]]:
    if rates is None:
        rates = []
    if type(rates) is not list or len(rates) > 256:
        raise ApiError(400, "最多提供 256 段费率")
    try:
        policy = Rules(**_fields({} if rules is None else rules))
        prices = [Rate(**_fields(item)) for item in rates]
        STAGES.get("exposure")()("check", (), policy, rates=prices)
        return policy, prices
    except (TypeError, ValueError, OverflowError):
        raise ApiError(400, "规则或费率字段无效") from None


def _edits(report, reviews, operator, reason):
    fields = Review.__dataclass_fields__
    prior = [Review(**{k: r[k] for k in fields}) for r in report["reviews"]]
    if reviews is None:
        return prior
    inherited = set(prior)
    if type(reviews) is not list or len(reviews) > 2000:
        raise ApiError(400, "每次可提交最多 2000 条复核")
    result = []
    for item in reviews:
        if not isinstance(item, dict) or not item.keys() <= fields.keys() | {"before", "after"}:
            raise ApiError(400, "复核字段无效")
        data = _fields({k: item[k] for k in fields if k in item})
        data.setdefault("operator", operator)
        data.setdefault("reason", reason)
        data.setdefault("brand_id", None)
        try:
            edit = Review(**data)
        except (TypeError, ValueError):
            raise ApiError(400, "候选复核字段无效") from None
        # Immutable rows keep their attribution. A modified slice is a new review.
        if edit not in inherited and (edit.operator != operator or edit.reason != reason):
            raise ApiError(400, "新增或修改的复核须使用本次操作人和理由")
        result.append(edit)
    return result


def _observations(rows):
    for row in rows:
        candidates = tuple(Candidate(**c) for c in row["candidates"])
        yield Observation(**{**row, "candidates": candidates})


def summarize(summary, report):
    if len(_json(report).encode("utf-8")) > MAX_REPORT:
        raise ApiError(413, "报告记录过大，请缩短分析片段或减少复核条目")
    return {
        **summary,
        "known_ms": report["known_ms"],
        "unknown_ms": report["unknown_ms"],
        "brand_count": len(report["brands"]),
    }


def _published(row):
    if row["status"] != "finished" or not row["revision"]:
        raise StoreConflict("任务尚无可用报告")
    return row


def _exports(row):
    versions, state = [], "preparing" if row["revision"] else "none"
    for action in row["audit"]:
        if action["action"] == "exported":
            versions.append(json.loads(action["reason"]))
            if action["revision"] == row["revision"]:
                state = "ready"
        elif (
            action["action"] == "export_failed"
            and action["revision"] == row["revision"]
            and state != "ready"
        ):
            state = "failed"
    return versions, state


class FootballReports:
    """所有读操作由数据库内的任务和受控名称定位，调用者不提供本机路径。"""

    def __init__(self, root: Path):
        self.root = local(root)
        self.root.mkdir(parents=True, exist_ok=True)
        local(self.root / "jobs").mkdir(exist_ok=True)
        db = local(self.root / "football.sqlite3")
        for item in (db, *(local(db.with_name(db.name + x)) for x in ("-shm", "-wal", "-journal"))):
            if item.exists():
                regular(item)
        self.store = FootballStore(db)
        self.acceptance = AcceptanceService(self.store)
        self._export_lock = threading.RLock()

    def _recover_exports(self):
        """重启时，分析已提交但报告未发布的修订须可手动重试。"""
        with self.store._transaction(write=True) as conn:
            interrupted = conn.execute(
                """SELECT id, revision FROM jobs j WHERE status='finished' AND NOT EXISTS (
                    SELECT 1 FROM audit a WHERE a.job_id=j.id AND a.revision=j.revision
                    AND a.action IN ('exported','export_failed')
                )"""
            ).fetchall()
            for row in interrupted:
                _audit(
                    conn,
                    row["id"],
                    _now(),
                    "export_failed",
                    revision=row["revision"],
                    reason="上次报告导出中断，请手动重试",
                )

    def get(self, job_id: str, *, detail: bool = False) -> dict:
        row = self.store.get(job_id, detail=detail)
        if not detail:
            return brief(row)
        row["exports"], row["export_status"] = _exports(row)
        return row

    def list_jobs(self, *, limit=50, offset=0, status=None) -> dict:
        _page(limit, offset, 100)
        count, rows = self.store.list_jobs(limit=limit, offset=offset, status=status)
        return {"total": count, "items": [brief(row) for row in rows]}

    def history(self, job_id: str) -> list[dict]:
        with self.store._transaction() as conn:
            _job(conn, job_id)
            return [
                dict(item)
                for item in conn.execute(
                    """SELECT revision,at,action,operator,reason FROM audit
                    WHERE job_id=? AND action IN ('finished','revised') ORDER BY revision""",
                    (job_id,),
                )
            ]

    def report(self, job_id: str, revision: int | None = None) -> dict:
        with self.store._transaction() as conn:
            current = _published(_job(conn, job_id))["revision"]
            if revision is None:
                revision = current
            if type(revision) is not int or not 1 <= revision <= current:
                raise StoreNotFound("找不到该修订")
            record = conn.execute(
                "SELECT report FROM reports WHERE job_id=? AND revision=?", (job_id, revision)
            ).fetchone()
            if not record:
                raise StoreNotFound("找不到该修订")
            return json.loads(record[0])

    def analysis_report(
        self,
        job_id: str,
        *,
        expected_revision: int,
        expected_seq: int,
        approve_llm: bool,
        approval_token: str | None,
        edit: str = "",
        previous: str = "",
    ) -> dict:
        row = _published(self.store.get(job_id))
        if row["source_kind"] == "image":
            raise ApiError(400, "单帧诊断不能生成曝光分析报告")

        def check_version():
            view = self.acceptance.get(job_id)
            if view["revision"] != expected_revision or view["seq"] != expected_seq:
                raise StoreConflict("报告或签认已改变，请刷新后重新预览")

        check_version()
        report = self.report(job_id, expected_revision)
        # 外部调用期间不持有数据库事务或发布锁。返回前再次确认草稿仍适用。
        draft = analysis_draft(
            report,
            edit=edit,
            previous=previous,
            job_id=job_id,
            revision=expected_revision,
            seq=expected_seq,
            approve_llm=approve_llm,
            approval_token=approval_token,
        )
        check_version()
        return draft

    def source(self, job_id: str) -> Path:
        folder = job_dir(self.root, job_id)
        with self.store._transaction() as conn:
            row = _job(conn, job_id)
            if row["source_kind"] not in ("file", "video", "image"):
                raise StoreNotFound("直播没有本机原文件")
            config = json.loads(
                conn.execute("SELECT config FROM jobs WHERE id=?", (job_id,)).fetchone()[0]
            )
        source = config.get("source", {})
        if row["revision"] and row["summary"].get("source_sha256") != source.get("sha256"):
            raise StoreConflict("报告中的源文件摘要与登记记录不符")
        return source_file(folder, source)

    def _frames(self, row) -> list:
        folder = job_dir(self.root, _published(row)["id"])
        path = regular(folder / "frames.json")
        if path.stat().st_size > MAX_MANIFEST:
            raise StoreError("帧清单超出本机容量限制")
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_MANIFEST + 1)
            if len(raw) > MAX_MANIFEST:
                raise StoreError("帧清单超出本机容量限制")
            frames = json.loads(raw.decode("utf-8"))
            if type(frames) is not list or len(frames) != row["summary"]["media"]["sampled_frames"]:
                raise StoreError("帧清单和任务记录不一致")
            if hashlib.sha256(raw).hexdigest() != row["summary"]["frames_sha256"]:
                raise StoreError("帧记录摘要与原始登记不一致")
            return frames
        except (ValueError, KeyError, RecursionError, OSError, TypeError):
            raise StoreError("本机帧清单不可用") from None

    def frames(self, job_id: str, *, limit=50, offset=0) -> dict:
        _page(limit, offset, 200)
        frames = self._frames(self.store.get(job_id))
        return {"total": len(frames), "items": frames[offset : offset + limit]}

    def evidence(self, job_id: str, frame_index: int, kind: str) -> Path:
        if (
            type(frame_index) is not int
            or not 0 <= frame_index < 10**20
            or kind not in ("original", "overlay", "mask")
        ):
            raise ApiError(400, "请指定有效的原始帧号和图片种类")
        frames = self._frames(self.store.get(job_id))
        frame = next((f for f in frames if f["frame_index"] == frame_index), None)
        ext = "png" if kind == "mask" else "jpg"
        path = f"frames/{frame_index:09d}/{kind}.{ext}"
        if not frame or frame[kind] != path:
            raise StoreNotFound("没有保存该帧图片，请检查帧号和图片预算")
        return verified(job_dir(self.root, job_id) / path, frame[kind + "_sha256"])

    def _draft(
        self,
        job_id: str,
        *,
        expected_revision: int,
        operator: str,
        reason: str,
        expected_seq: int | None = None,
        reviews: list[dict] | None = None,
        rules: dict | None = None,
        rates: list[dict] | None = None,
    ) -> dict:
        """复用同一核算路径。预览不写业务表、审计或文件。"""
        operator, reason = text(operator, 96), text(reason, 512)
        view = self.acceptance.get(job_id)
        if expected_seq is not None and (
            type(expected_seq) is not int or expected_seq != view["seq"]
        ):
            raise StoreConflict("验收记录已变化，请重新核对")
        row = _published(self.store.get(job_id, detail=True))
        if (
            type(expected_revision) is not int
            or row["revision"] != expected_revision
            or view["revision"] != expected_revision
        ):
            raise StoreConflict("当前报告已改变，请先核对最新修订")
        if row["source_kind"] == "image":
            raise StoreConflict("单图只提供定位，不能进行计时复核或计价")
        old = row["report"]
        policy, prices = pricing(
            old["rules"] if rules is None else rules,
            old["rates"] if rates is None else rates,
        )
        edits = _edits(old, reviews, operator, reason)
        report = STAGES.get("exposure")()(
            row["video_id"],
            _observations(row["observations"]),
            policy,
            reviews=edits,
            rates=prices,
        )
        if report == old:
            raise StoreConflict("报告内容没有变化")
        draft = {
            "job_id": job_id,
            "expected_revision": expected_revision,
            "expected_seq": view["seq"],
            "operator": operator,
            "reason": reason,
            "summary": summarize(row["summary"], report),
            "report": report,
        }
        draft["preview_sha256"] = hashlib.sha256(_json(draft).encode("utf-8")).hexdigest()
        return draft

    def preview(self, job_id: str, **fields) -> dict:
        with self._export_lock:
            return self._draft(job_id, **fields)

    def revise(
        self,
        job_id: str,
        *,
        expected_revision: int,
        operator: str,
        reason: str,
        reviews: list[dict] | None = None,
        rules: dict | None = None,
        rates: list[dict] | None = None,
        expected_seq: int | None = None,
        preview_sha256: str | None = None,
    ) -> dict:
        with self._export_lock:
            draft = self._draft(
                job_id,
                expected_revision=expected_revision,
                operator=operator,
                reason=reason,
                expected_seq=expected_seq,
                reviews=reviews,
                rules=rules,
                rates=rates,
            )
            if preview_sha256 is not None and (
                expected_seq is None or preview_sha256 != draft["preview_sha256"]
            ):
                raise StoreConflict("提交与预览不一致，请重新核对")
            self.store.revise(
                job_id,
                expected_revision,
                draft["report"],
                operator=draft["operator"],
                reason=draft["reason"],
                summary=draft["summary"],
                expected_seq=draft["expected_seq"],
            )
            del draft
            self._automatic(job_id, expected_revision + 1)
            return self.get(job_id, detail=True)

    def _automatic(self, job_id, revision):
        """导出失败不能抹去已提交的分析或复核，允许稍后用当前版本重新导出。"""
        try:
            self._export(job_id, assist=None, expected=revision)
        except Exception:
            with suppress(StoreError), self.store._transaction(write=True) as conn:
                _audit(
                    conn,
                    job_id,
                    _now(),
                    "export_failed",
                    revision=revision,
                    reason="本机报告导出未完成，请检查空间和证据后重试",
                )

    def export(self, job_id: str, *, assist: dict | None = None) -> dict:
        return self._export(job_id, assist=assist, expected=None)

    def release(
        self,
        job_id: str,
        *,
        expected_revision: int,
        expected_seq: int,
        approve_assist: bool,
        assist_fn,
    ) -> dict:
        """Only transmit an explicitly approved aggregate for the exact reviewed revision."""
        with self._export_lock:
            visible = self.acceptance.get(job_id)
            if visible["revision"] != expected_revision or visible["seq"] != expected_seq:
                raise StoreConflict("报告或签认已改变，请刷新后再导出")
            current = _published(self.store.get(job_id))
            if current["revision"] != expected_revision:
                raise StoreConflict("当前修订已改变，请重新核对")
            assisted = None
            if approve_assist:
                # No video, credentials or identifying text ever cross this boundary.
                if current["source_kind"] == "image":
                    raise ApiError(400, "单帧诊断没有需要外部排序的曝光指标")
                assisted = assist_fn(self.report(job_id, expected_revision), approved=True)
            result = self._export(
                job_id, assist=assisted, expected=expected_revision, expected_seq=expected_seq
            )
            return {
                **result,
                "assist_mode": assisted["mode"] if assisted else "local",
                "assist_reason": assisted["reason"] if assisted else "not_approved",
            }

    def _export(self, job_id, *, assist, expected, expected_seq=None):
        with self._export_lock:
            row = _published(self.store.get(job_id, detail=True))
            revision = row["revision"]
            if expected is not None and revision != expected:
                raise StoreConflict("请刷新报告后重试")
            folder = job_dir(self.root, job_id)
            acceptance = self.acceptance.get(job_id)
            if acceptance["revision"] != revision or (
                expected_seq is not None and acceptance["seq"] != expected_seq
            ):
                raise StoreConflict("修订已改变，请刷新后重试")
            bundle = None
            if acceptance["state"] in ("pending", "accepted", "returned"):
                bundle = self.acceptance.export(job_id)
                if (
                    bundle["seq"] != acceptance["seq"]
                    or not self.acceptance.verify(bundle)["current"]
                ):
                    raise StoreConflict("签认已改变，请刷新后重试")
            seq = acceptance["seq"]
            del acceptance
            name = f"r{revision}-{uuid4().hex[:16]}"
            try:
                with TemporaryDirectory(dir=local(self.root), prefix=".publish-") as tmp:
                    stage = Path(tmp)
                    result = STAGES.get("report-export")()(
                        row,
                        self._frames(row),
                        folder,
                        stage / name,
                        acceptance=bundle,
                        assist=assist,
                    )
                    result.update(
                        revision=revision,
                        sha256=result["archive_sha256"],
                        acceptance_seq=seq,
                        acceptance_version=bundle["version"] if bundle else None,
                        acceptance_status=bundle["status"] if bundle else None,
                    )
                    self._publish(job_id, stage, local(folder / "reports"), result)
                    return result
            except (OSError, ConfigError):
                raise ApiError(409, "报告导出失败，请核对修订、证据、签认和本机空间") from None

    def _publish(self, job_id, stage, reports, result):
        reports.mkdir(exist_ok=True)
        revision = result["revision"]
        moved = []
        try:
            with self.store._transaction(write=True) as conn:
                row = _published(_job(conn, job_id))
                seq = conn.execute(
                    "SELECT coalesce(max(seq),0) FROM acceptance_events WHERE job_id=?", (job_id,)
                ).fetchone()[0]
                if row["revision"] != revision or seq != result["acceptance_seq"]:
                    raise StoreConflict("报告或签认已改变，请刷新后再次导出")
                for name in (result["directory"], result["archive"]):
                    dst = local(reports / name)
                    if dst.exists():
                        raise StoreConflict("导出名称发生冲突，请重试")
                    (stage / name).rename(dst)
                    moved.append(dst)
                _audit(conn, job_id, _now(), "exported", revision=revision, reason=_json(result))
        except BaseException:
            for path in reversed(moved):
                path.rename(stage / path.name)
            raise

    def archive(self, job_id: str, archive: str) -> Path:
        if type(archive) is not str or not _ARCHIVE.fullmatch(archive):
            raise StoreNotFound("压缩包名称无效")
        reports = job_dir(self.root, job_id) / "reports"
        with self.store._transaction() as conn:
            _published(_job(conn, job_id))
            for row in conn.execute(
                "SELECT reason FROM audit WHERE job_id=? AND action='exported' ORDER BY seq DESC",
                (job_id,),
            ):
                entry = json.loads(row[0])
                if entry["archive"] == archive:
                    digest = entry["archive_sha256"]
                    break
            else:
                raise StoreNotFound("没有登记该报告包")
        return verified(reports / archive, digest)

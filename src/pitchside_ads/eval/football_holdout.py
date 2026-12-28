"""只对两份预注册的发布版本执行正式测试约束，合成与其他版本仍可独立实验。

读取选模时已提交的决策，复算三种子选择。第一次预测前独占创建凭据，
避免并发命令与误重试。执行中断保留凭据与运行信息，须先调查已处理的帧。
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from pitchside_ads.common.errors import ConfigError, FileFormatError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.common.paths import get_workspace, run_dir, runs_dir
from pitchside_ads.common.run import Run
from pitchside_ads.common.runs import RUN_REF, list_runs
from pitchside_ads.eval.football_selection import (
    finalize_selection,
    select_board_protocol,
    select_logo_protocol,
    verify_lineage,
    verify_logo_conditions,
)

BOARD = "football-board-sn@f0ada83eb26d"
LOGO = "football-logo-ee@2f4c5d36ca44"

_RELEASES = {
    BOARD: ("board", "soccernet", "mask-eval", select_board_protocol),
    LOGO: ("logo", "exposure", "obb-eval", select_logo_protocol),
}


def check_generic_split(dataset: str, part: str = "test") -> None:
    """通用评估、后端测速和导出核对均不能提前对预注册测试集做预测。"""
    if part == "test" and dataset in _RELEASES:
        raise ConfigError(
            "预注册足球测试集仅限冻结后的专项评估",
            hint="普通评估加 --part val，测速用 scripts/benchmark_football.py，导出可加 --check-images 0",
        )


def _git(*args: str) -> str:
    try:
        done = subprocess.run(
            ["git", *args], cwd=get_workspace(), capture_output=True, check=True, timeout=10
        )
        return done.stdout.decode("utf-8").strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ConfigError("无法从本地 Git 提交中读取正式选模记录") from exc


def _ticket(dataset: str, stage: str) -> Path:
    name, version = dataset.split("@")
    return runs_dir() / name / stage / f".holdout-{version}.json"


def verify_choice(report: dict, doc: dict) -> tuple[dict, str]:
    """只用传入的选模表和评估身份复算，既不读取工作区，也不分配测试凭据。"""
    dataset = report["dataset"]
    task, _, stage, select = _RELEASES[dataset]
    name = dataset.partition("@")[0]
    try:
        rows = doc["rows"]
        stats = select(rows)
        if task == "board":
            verify_lineage(rows, stats)
        else:
            verify_logo_conditions(rows)
        stats, best, fingerprint = finalize_selection(rows, stats, doc.get("hflip"))
        params = report.get("params", {})
        if (
            not isinstance(params, dict)
            or (best.get("hflip") is True and params.get("hflip") is not True)
            or (not best.get("hflip") and "hflip" in params)
        ):
            raise ConfigError("镜像推理设置与获选记录不符")
        if (
            doc["schema"] != "football-validation-choice-v1"
            or doc["checkpoints_read"] is not True
            or doc["task"] != task
            or doc["dataset"] != dataset
            or doc["fingerprint"] != fingerprint
            or canonical_json(doc["statistics"]) != canonical_json(stats)
            or canonical_json(doc["selected"]) != canonical_json(best)
            or any(
                len({row[k] for row in rows}) != len(rows)
                for k in ("model", "calibration", "mlflow_run")
            )
            or any(any(row[k] != report[k] for k in ("dataset_fp", "split_fp")) for row in rows)
        ):
            raise ConfigError("三种子选模结果不一致")
        ref = best["calibration"]
        if (
            not RUN_REF.fullmatch(ref)
            or not ref.startswith(f"{name}/{stage}/")
            or ref != report["thresholds_from"]
            or any(best[k] != report[k] for k in ("model", "threshold", "weights_sha256"))
        ):
            raise ConfigError("模型、权重、验证引用或阈值与获选记录不符")
        return best, fingerprint
    except (AttributeError, KeyError, TypeError, ValueError, StopIteration) as exc:
        raise ConfigError("选模记录不完整或校准证据缺失") from exc


def _decision(report: dict, commit: str) -> dict:
    """正式测试仅从已提交的决策和本地验证归档读取证据。"""
    dataset = report["dataset"]
    _, prefix, stage, _ = _RELEASES[dataset]
    name = dataset.partition("@")[0]
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit):
        raise ConfigError("选模提交须为完整 Git 提交号")
    try:
        doc = json.loads(_git("show", f"{commit}:docs/{prefix}-choice.json"))
        best, fingerprint = verify_choice(report, doc)
        path = run_dir(stage, best["calibration"].split("/")[-1], name) / "metrics.json"
        if hash_file(path) != best["metrics_sha256"]:
            raise ConfigError("验证指标与已提交的选模摘要不符")
        return {"choice_commit": commit, "choice_fp": fingerprint}
    except (OSError, AttributeError, KeyError, TypeError, ValueError, StopIteration) as exc:
        raise ConfigError("已提交的选模记录不完整或校准证据缺失") from exc


def _board_choice(dataset: str, stage: str, decision: dict, *, claim: bool = False) -> None:
    """栏面两阶段分别计次，按全部候选行和复算统计绑定同一次选模，允许跨提交。"""
    if dataset != BOARD:
        return
    name, version = dataset.split("@")
    other = "mask-negatives" if stage == "mask-eval" else "mask-eval"
    sibling = _ticket(dataset, other)
    shared = runs_dir() / name / f".holdout-choice-{version}.json"
    fingerprint = decision["choice_fp"]
    try:
        # 兼容先前只有分阶段凭据的归档。独立回查不需要补写共享文件。
        if sibling.exists():
            prior = read_json(sibling)
            if not isinstance(prior, dict) or prior.get("choice_fp") != fingerprint:
                raise ConfigError("栏面正式测试和无栏核验的选模指纹不一致")
        if claim:
            # 两个不同阶段可同时通过 authorize。先抢占同一路径，再消耗各自的凭据。
            try:
                with shared.open("x", encoding="utf-8") as stream:
                    stream.write(canonical_json({"choice_fp": fingerprint}) + "\n")
            except FileExistsError:
                pass
        if (claim or shared.exists()) and read_json(shared) != {"choice_fp": fingerprint}:
            raise ConfigError("栏面正式测试和无栏核验须使用同一份选模记录")
    except (OSError, FileFormatError) as exc:
        raise ConfigError("无法读取栏面跨阶段选模凭据，请先检查并发进程和记录完整性") from exc


def authorize(frozen: dict, stage: str) -> dict:
    """只在取得真实测试样本之前调用。版本完整性检查仍会计算所有分区的字节摘要。"""
    dataset = frozen["dataset"]
    if dataset not in _RELEASES:
        return {}
    if stage != _RELEASES[dataset][2] and not (stage == "mask-negatives" and dataset == BOARD):
        raise ConfigError("测试阶段与冻结任务不一致")
    prior = list_runs(dataset=dataset.partition("@")[0], stage=stage)
    if _ticket(dataset, stage).exists() or any(
        r["inputs"].get("dataset") == dataset
        and "calibration" in r["inputs"]
        and r["status"] == "succeeded"
        for r in prior
    ):
        raise ConfigError("该发布版本已有正式测试记录或执行凭据，禁止重复预测")
    decision = _decision(frozen, _git("rev-parse", "HEAD"))
    _board_choice(dataset, stage, decision)
    return decision


def claim(run: Run, decision: dict) -> None:
    """在模型和预测器准备好后、首个测试样本进入模型前取得唯一执行权。"""
    dataset = run.info["inputs"]["dataset"]
    if dataset not in _RELEASES:
        return
    code = run.info["code"]
    if (
        not decision
        or code["dirty"] is not False
        or not code["git_commit"]
        or not decision["choice_commit"].startswith(code["git_commit"])
    ):
        raise ConfigError("正式测试须使用同一份干净的已提交代码")
    _board_choice(dataset, run.stage, decision, claim=True)
    receipt = {"ref": run.ref, **decision}
    try:
        with _ticket(dataset, run.stage).open("x", encoding="utf-8") as stream:
            stream.write(canonical_json(receipt) + "\n")
    except FileExistsError as exc:
        raise ConfigError("该阶段已经开始过正式测试，禁止重复执行") from exc
    for key, value in decision.items():
        run.add_input(key, value)


def audit(report: dict, info: dict) -> dict:
    """从运行当时的 Git 提交回查，后续文档提交不会改变既有测试的选择依据。"""
    dataset = report["dataset"]
    if dataset not in _RELEASES:
        return {}
    commit = info["inputs"].get("choice_commit")
    expected = _decision(report, commit)
    code = info["code"]
    receipt = read_json(_ticket(dataset, info["stage"]))
    if (
        receipt != {"ref": info["ref"], **expected}
        or not code["git_commit"]
        or not commit.startswith(code["git_commit"])
        or code["dirty"] is not False
    ):
        raise ConfigError("正式测试凭据与运行记录或选模提交不一致")
    _board_choice(dataset, info["stage"], expected)
    return expected

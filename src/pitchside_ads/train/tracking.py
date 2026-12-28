"""本地 MLflow 记录（ADR 0022）：方便浏览和对比的视图，不是事实来源。

事实来源是平台自己的运行记录：一些普通文件，不依赖任何服务。MLflow 只是把几十次训练的参数和曲线放在一起看。
所以这里的每个方法都不会抛出异常：MLflow 没装、数据库坏了、记录时出了错，只告警一次，之后不再尝试，训练照常进行。

数据存在工作区的 mlflow/mlflow.db（SQLite）里，上传的文件放在 mlflow/artifacts/。平台的 run.json 写上 MLflow 的编号，MLflow 里也写上平台运行的
引用（标签 pitchside.ref），两边可以互相找到。训练框架（例如 Ultralytics）也记进同一条 MLflow 记录。
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.paths import area_dir
from pitchside_ads.common.run import Run

logger = logging.getLogger(__name__)
MLFLOW_DB = "mlflow.db"


def tracking_uri() -> str:
    """本地 MLflow 的地址：工作区 mlflow/ 下的 SQLite 数据库。"""
    folder = area_dir("mlflow")
    folder.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(folder / MLFLOW_DB).as_posix()}"


class TrackingUnavailableError(PitchsideError):
    """没有安装 mlflow，打不开本地界面。"""


def ui_command(host: str = "127.0.0.1", port: int = 5000) -> list[str]:
    """打开本地 MLflow 界面的命令：用当前的 Python 运行 mlflow，指向工作区里的数据。

    Raises:
        TrackingUnavailableError: 没有安装 mlflow。
    """
    if importlib.util.find_spec("mlflow") is None:
        raise TrackingUnavailableError(
            "没有安装 mlflow，打不开本地界面", hint="执行 uv sync --extra train"
        )
    return [
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", tracking_uri(),
        "--default-artifact-root", artifact_location(),
        "--host", host, "--port", str(port),
    ]  # fmt: skip


def artifact_location() -> str:
    """MLflow 存放文件的位置：工作区 mlflow/artifacts/。不指定时，它会放到当前目录下的 mlruns/。"""
    return (area_dir("mlflow") / "artifacts").as_uri()


class Tracker:
    """一次训练的 MLflow 记录。所有方法都不抛异常。

    Args:
        enabled: 配方里 tracking.mlflow 的值。
        experiment: MLflow 的实验名。

    Attributes:
        run_id: MLflow 的记录编号；没有在记录时为 None。
        uri: 正在使用的地址；没有在记录时为 None。
    """

    def __init__(self, enabled: bool, experiment: str) -> None:
        self.enabled = enabled
        self.experiment = experiment
        self.run_id: str | None = None
        self.uri: str | None = None
        self._mlflow: Any = None
        self._run: Run | None = None
        self._previous_uri: str | None = None
        self._manages_uri = False

    def start(self, run: Run, config: Mapping[str, Any]) -> str | None:
        """开始记录：写入实际生效的配置和平台运行的引用，把 MLflow 编号记进 run.json。"""
        self._run = run
        run.summary["tracking"] = "disabled" if not self.enabled else "unavailable"
        if not self.enabled:
            return None
        if importlib.util.find_spec("mlflow") is None:
            logger.warning(
                "没有安装 mlflow，这次训练不记录到 MLflow（安装：uv sync --extra train）"
            )
            self.enabled = False
            return None
        try:
            import mlflow

            self._mlflow = mlflow
            if getattr(mlflow, "active_run", lambda: None)() is not None:
                raise RuntimeError("已存在外部 MLflow 运行，拒绝覆盖")
            self.uri = tracking_uri()
            # set_tracking_uri 同时影响本进程和子进程环境。保存调用方显式设置的地址，
            # 未显式设置时恢复为 None，使默认地址继续跟随工作区变化。
            if callable(getattr(mlflow, "get_tracking_uri", None)):
                self._previous_uri = (
                    mlflow.get_tracking_uri() if mlflow.is_tracking_uri_set() else None
                )
                self._manages_uri = True
            mlflow.set_tracking_uri(self.uri)
            if (
                mlflow.get_experiment_by_name(self.experiment) is None
            ):  # 新实验：文件也放进工作区的 mlflow/
                mlflow.create_experiment(self.experiment, artifact_location=artifact_location())
            mlflow.set_experiment(self.experiment)
            active = mlflow.start_run(
                run_name=run.run_id,
                tags={
                    "pitchside.ref": run.ref,
                    "pitchside.command": run.info["command"],
                    **{f"pitchside.{k}": str(v) for k, v in run.info["inputs"].items()},
                    **{
                        f"pitchside.{k}": str(v)
                        for k, v in run.info["code"].items()
                        if v is not None
                    },
                },
            )
            self.run_id = active.info.run_id
            run.set_mlflow_run(self.run_id)
            mlflow.log_params({k: str(v)[:500] for k, v in _flatten(config).items()})
            run.summary["tracking"] = "active"
        except Exception as exc:
            self._fail(exc)
        return self.run_id

    def log_epoch(self, row: Mapping[str, Any]) -> None:
        """记录一轮的指标（epoch 作为步数）。"""
        if self.run_id is None:
            return
        try:
            numbers = {
                k: float(v) for k, v in row.items() if k != "epoch" and isinstance(v, int | float)
            }
            self._mlflow.log_metrics(
                {k.replace("-", "_"): v for k, v in numbers.items()}, step=int(row["epoch"])
            )
        except Exception as exc:
            self._fail(exc)

    def finish(self, ok: bool, artifacts: Iterable[Path] = ()) -> None:
        """结束记录：上传几个小文件（每轮指标、配置、模型说明），标记成功或失败。"""
        if self.run_id is None:
            return
        try:
            for path in artifacts:
                if Path(path).is_file():
                    self._mlflow.log_artifact(str(path))
            self._mlflow.end_run(status="FINISHED" if ok else "FAILED")
            self._run.summary["tracking"] = "finished" if ok else "failed"
        except Exception as exc:
            self._fail(exc)

        finally:
            self._restore_uri()

    def _restore_uri(self) -> None:
        if not self._manages_uri:
            return
        self._manages_uri = False
        try:
            if self._mlflow.get_tracking_uri() == self.uri:
                self._mlflow.set_tracking_uri(self._previous_uri)
        except Exception as exc:
            self._run.summary["tracking"] = "degraded"
            self._run.summary["tracking_error"] = type(exc).__name__
            logger.warning("恢复 MLflow 地址失败：%s", type(exc).__name__)

    def _fail(self, exc: Exception) -> None:
        logger.warning("MLflow 记录出错，之后不再记录，训练照常进行：%s", exc)
        if self.run_id:
            with contextlib.suppress(Exception):
                self._mlflow.end_run(status="FAILED")
        self._run.summary["tracking"] = "degraded"
        self._run.summary["tracking_error"] = type(exc).__name__
        self._restore_uri()
        self.uri = None
        self.run_id = None
        self.enabled = False


def _flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """把嵌套的配置摊平成“framework.epochs”这样的键。"""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat

"""后端运行期间共用的东西：工作区、数据库、检测器、批量任务。启动时创建一次，关闭时收尾。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from fastapi import Request

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.models.catalog import list_models
from pitchside_api.catalog import missing_thresholds
from pitchside_api.config import DEFAULT_ALARM_CLASS, ApiConfig
from pitchside_api.db import DB_FILE, Database, api_dir
from pitchside_api.detector import Detector
from pitchside_api.schemas import CurrentModel

logger = logging.getLogger(__name__)
KEY_MODEL, KEY_BACKEND, KEY_ALARM = "current_model", "current_backend", "alarm_class"


@dataclass
class AppState:
    """后端的全部运行状态。"""

    config: ApiConfig
    workspace: Path
    db: Database
    detector: Detector
    alarm_class: str

    @classmethod
    def open(cls, config: ApiConfig) -> AppState:
        """启动：找到工作区，打开数据库，加载当前模型。

        Raises:
            WorkspaceError: 找不到工作区。
            DatabaseError: 数据库打不开。
        """
        workspace = get_workspace()
        db = Database(api_dir() / DB_FILE)
        if config.alarm_class:
            db.set_setting(KEY_ALARM, config.alarm_class)
        alarm_class = db.get_setting(KEY_ALARM) or DEFAULT_ALARM_CLASS
        state = cls(config, workspace, db, Detector(), alarm_class)
        state.load_startup_model()
        return state

    def load_startup_model(self) -> None:
        """FR-W3：上次选择的模型；没有或加载不了时，取模型列表里第一个阈值齐全的非模拟模型（新的在前）。

        加载不了的模型写一条警告，接着试下一个；一个都不行时照常启动，检测接口返回“还没有可用的模型”。
        """
        saved = self.db.get_setting(KEY_MODEL)
        candidates: list[tuple[str, str | None]] = []
        if saved:
            candidates.append((saved, self.db.get_setting(KEY_BACKEND) or None))
        candidates += [
            (e.card.ref, None)
            for e in list_models()
            if not e.card.simulated and not missing_thresholds(e)
        ]
        tried: set[str] = set()
        for ref, backend in candidates:
            if ref in tried:
                continue
            tried.add(ref)
            try:
                model = self.detector.load(ref, backend)
            except PitchsideError as exc:
                logger.warning("模型 %s 加载不了：%s（%s）", ref, exc.message, exc.hint or "")
                continue
            logger.info("当前模型：%s（后端 %s）", model.display_name, model.backend)
            return
        logger.warning("没有可用的模型：检测接口会返回 503，直到在“模型”页选好模型")

    def switch_model(self, ref: str, backend: str | None) -> CurrentModel:
        """切换当前模型并记住（下次启动用它）。"""
        model = self.detector.load(ref, backend)
        self.db.set_setting(KEY_MODEL, model.ref)
        self.db.set_setting(KEY_BACKEND, backend or "")
        logger.info("切换到模型 %s（后端 %s）", model.display_name, model.backend)
        current = self.current_model()
        if current is None:  # 刚加载成功，不会走到这里
            raise RuntimeError("切换模型之后没有当前模型")
        return current

    def current_model(self) -> CurrentModel | None:
        """当前模型的说明；没有时为 None。"""
        model = self.detector.model
        if model is None:
            return None
        return CurrentModel(
            ref=model.ref,
            display_name=model.display_name,
            backend=model.backend,
            classes=list(model.classes),
            display_names=dict(model.names),
            thresholds=dict(model.thresholds),
            alarm_class=self.alarm_class,
            alarm_class_known=self.alarm_class in model.classes,
        )

    def close(self) -> None:
        """关闭时收尾。"""


def get_state(request: Request) -> AppState:
    """接口函数用它拿到运行状态（FastAPI 的依赖注入）。"""
    return request.app.state.pitchside

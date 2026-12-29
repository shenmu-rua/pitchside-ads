"""Resolve fixed local validation records or pinned offline packages for queued analysis."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError, PitchsideError, WorkspaceError
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.naming import check_name
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.run import RUN_FILE
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.football import bundle, inference
from pitchside_ads.football.brand_gallery import local_file, local_path, read_gallery
from pitchside_ads.models.card import MODEL_JSON, ModelCard
from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.predictor import PREDICTORS

if TYPE_CHECKING:
    from pitchside_ads.football.plugins.brand_dino import BrandDino

_STAGE = {"board": board_masks.STAGE, "logo": logo_obb.STAGE}
_TASK = {"board": "segment", "logo": "obb"}
_GEOMETRY = {"board": "visible_board_mask_union", "logo": logo_obb.GEOMETRY}
_NAME = {"board": "栏面分割", "logo": "标志四角点"}
_SHA = re.compile(r"[a-f0-9]{64}")
_SIMPLE = re.compile(r"[\w.+-]{1,128}")


@contextmanager
def _checked(message="模型来源或校准记录无效，请重新核对"):
    try:
        yield
    except (
        PitchsideError,
        OSError,
        TypeError,
        KeyError,
        ValueError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
        ImportError,
    ) as exc:
        # Filesystem paths and underlying framework diagnostics stay server-side.
        raise ConfigError(message) from exc


def _require(ok):
    if not ok:
        raise ConfigError("足球模型身份、来源或参数不一致")


def _json(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs))
    return obj


def _read(path):
    raw = local_file(path).read_bytes()
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    _require(isinstance(data, dict))
    _json(data)
    return data, hashlib.sha256(raw).hexdigest()


def _ref(value, stage):
    _require(isinstance(value, str) and value.isascii() and RUN_REF.fullmatch(value))
    dataset, part, _ = value.split("/")
    _require(part == stage)
    return check_name(dataset)


def _run(root, ref, stage):
    dataset = _ref(ref, stage)
    folder = root / ref
    row, sha = _read(folder / RUN_FILE)
    _require(
        row["ref"] == ref
        and row["stage"] == stage
        and row["dataset"] == dataset
        and row["status"] == "succeeded"
        and row["run_id"] == folder.name
        and row.get("simulated", False) is False
        and row["summary"].get("simulated", False) is False
    )
    return folder, row, sha


def _settings(card, record, role):
    dataset = _ref(card.ref, "train")
    _require(
        _ref(record["ref"], _STAGE[role]) == dataset and card.dataset.startswith(dataset + "@")
    )
    threshold = record["threshold"]
    _require(
        card.task == _TASK[role]
        and card.classes == [role]
        and card.simulated is False
        and record["part"] == "val"
        and record["simulated"] is False
        and record["thresholds_from"] == record["ref"]
        and record["operator"] == ">="
        and record["half"] is False
        and record["geometry"] == _GEOMETRY[role]
        and record["model"] == card.ref
        and _SHA.fullmatch(record["weights_sha256"])
        and type(threshold) in (int, float)
        and 0 < threshold <= 1
        and type(card.imgsz) is int
        and card.imgsz > 0
        and _SIMPLE.fullmatch(card.arch)
        and _SIMPLE.fullmatch(card.predictor)
        and not PREDICTORS.entry(card.predictor).meta.get("simulated")
        and all(
            record[k] == getattr(card, k)
            for k in ("arch", "task", "imgsz", "predictor", "dataset", "dataset_fp")
        )
        and re.fullmatch(r"[a-z0-9_-]+@[a-f0-9]+", card.dataset)
        and all(
            re.fullmatch(r"fp1:sha256:[0-9a-f]{64}", record[k]) for k in ("dataset_fp", "split_fp")
        )
        and isinstance(record["params"], dict)
        and record["params"]["imgsz"] == card.imgsz
        and isinstance(record["params"]["device"], str)
        and re.fullmatch(r"(?:cpu|mps|cuda(?::[0-9]+)?|[0-9]+)?", record["params"]["device"])
    )
    if role == "board":
        _require(
            record["selection"] == "max(global_iou, threshold)"
            and threshold < 1
            and board_masks._best(record["sweep"])["threshold"] == threshold
        )
    else:
        _require(
            record["selection"] == "max(F1@0.50, threshold)"
            and type(record["tp"]) is int
            and record["tp"] > 0
            and record["iou_thresholds"] == list(logo_obb.IOU_THRESHOLDS)
            and _SHA.fullmatch(record["predictions_sha256"])
        )


@dataclass(frozen=True)
class _Source:
    entry: ModelEntry
    calibration: dict
    info: dict


def _source(identifier, role, entry, record, meta, device):
    card = entry.card
    _settings(card, record, role)
    details = {
        "id": identifier,
        "label": f"{_NAME[role]} · {card.arch} · {record['ref'].split('/')[-1]}",
        "model": card.ref,
        "calibration": record["ref"],
        "thresholds_from": record["ref"],
        "classes": card.classes,
        "task": card.task,
        "predictor": card.predictor,
        "arch": card.arch,
        "imgsz": card.imgsz,
        "geometry": record["geometry"],
        "part": "val",
        "simulated": False,
        "threshold": record["threshold"],
        "operator": ">=",
        "weights_sha256": record["weights_sha256"],
        "dataset": card.dataset,
        "dataset_fp": card.dataset_fp,
        "split_fp": record["split_fp"],
        "half": False,
        **meta,
    }
    if device is not None:
        details["params"] = {**record["params"], "device": device}
        details["validation_params"] = record["params"]
    else:
        details["verification"] = "metadata"
    return _Source(entry, record, details)


def _folder(path):
    return not path.is_symlink() and not path.is_junction() and path.is_dir()


def _candidates(root, stage):
    if not _folder(root):
        return
    for dataset in root.iterdir():
        area = dataset / stage
        if _folder(dataset) and _folder(area):
            for folder in area.iterdir():
                if _folder(folder):
                    yield folder.relative_to(root).as_posix()


def _local(identifier, role, device, *, lineage):
    _ref(identifier, _STAGE[role])
    root = local_path(str(runs_dir()))
    folder, evaluation, run_sha = _run(root, identifier, _STAGE[role])
    summary = evaluation["summary"]
    # Skip test records before opening their metrics. Never rank by test outcomes.
    _require(summary["part"] == "val" and "calibration" not in evaluation["inputs"])
    record, metrics_sha = _read(folder / "metrics.json")
    _require(
        metrics_sha == summary["metrics_sha256"]
        and record["ref"] == identifier
        and record["threshold"] == summary["threshold"]
        and all(
            record[k] == evaluation["inputs"][k]
            for k in ("model", "dataset", "dataset_fp", "weights_sha256", "split_fp")
        )
    )
    training, trained, train_sha = _run(root, record["model"], "train")
    raw, card_sha = _read(training / MODEL_JSON)
    card = ModelCard.from_dict(raw)
    _require(all(trained["inputs"][k] == record[k] for k in ("dataset", "dataset_fp")))
    filename = card.weights["best"]
    _require(
        isinstance(filename, str)
        and ":" not in filename
        and all(piece not in ("", ".", "..") for piece in filename.replace("\\", "/").split("/"))
    )
    entry = ModelEntry(card, training)
    weights = local_file(local_path(str(entry.weights)))
    _require(weights.is_relative_to(training))
    meta = {
        "source": "validation",
        "run_sha256": run_sha,
        "train_sha256": train_sha,
        "card_sha256": card_sha,
        "calibration_sha256": metrics_sha,
    }
    result = _source(identifier, role, entry, record, meta, device)
    if device is not None:
        inference._settings(entry, record)
        if "predictions_sha256" in record or "masks_fp" in record:
            local_file(folder / "predictions.jsonl")
            if role == "board":
                masks = folder / "masks"
                _require(_folder(masks))
                for directory, subdirs, files in masks.walk():
                    _require(all(_folder(directory / subdir) for subdir in subdirs))
                    _require(all(not (directory / file).is_symlink() for file in files))
        if lineage:
            target, frozen = inference.validation_source(card.ref, identifier)
            _require(
                target.part == "val"
                and not target.other_data
                and target.model == entry
                and _json(frozen) == _json(record)
            )
        elif "predictions_sha256" in record or "masks_fp" in record:
            _require(hash_file(folder / "predictions.jsonl") == record["predictions_sha256"])
            if role == "board":
                _require(fingerprint_folder(folder / "masks") == record["masks_fp"])
    return result


def _path(root, raw):
    _require(isinstance(raw, str) and raw and not raw.startswith(("\\", "//")))
    # Reject network paths and .. components before any filesystem calls.
    local_path(raw)
    return local_path(str(root / raw))


def _offline(identifier, role, device, root, config):
    _require(
        {"path", "manifest_sha256"}
        <= config.keys()
        <= {"path", "manifest_sha256", "choice", "choice_sha256"}
    )
    _require(("choice" in config) == ("choice_sha256" in config))
    folder = _path(root, config["path"])
    manifest, manifest_sha = _read(folder / bundle.MANIFEST)
    _require(manifest_sha == config["manifest_sha256"] and manifest["schema"] == bundle.SCHEMA)
    raw, card_sha = _read(folder / MODEL_JSON)
    record, metrics_sha = _read(folder / bundle.CALIBRATION)
    card = ModelCard.from_dict(raw)
    expected = {
        MODEL_JSON: card_sha,
        bundle.CALIBRATION: metrics_sha,
        bundle.WEIGHTS: record["weights_sha256"],
    }
    _require(
        manifest["sha256"] == expected
        and card.weights["best"] == bundle.WEIGHTS
        and card.weights["sha256"] == record["weights_sha256"]
        and card.thresholds_from == record["ref"]
        and card.thresholds == {role: record["threshold"]}
        and not card.aliases
        and not card.exports
    )
    local_file(folder / bundle.WEIGHTS)
    meta = {
        "source": "bundle",
        "manifest_sha256": manifest_sha,
        "card_sha256": card_sha,
        "calibration_sha256": metrics_sha,
    }
    choice = None
    if "choice" in config:
        choice = _path(root, config["choice"])
        proof, choice_sha = _read(choice)
        _require(
            choice_sha == config["choice_sha256"]
            and proof["schema"] == "football-validation-choice-v1"
            and proof["checkpoints_read"] is True
            and proof["selected"]["calibration"] == record["ref"]
            and proof["selected"].get("part", "val") == "val"
            and proof.get("part", "val") == "val"
        )
        meta["choice_sha256"] = choice_sha
    entry = ModelEntry(card, folder)
    result = _source(identifier, role, entry, record, meta, device)
    if device is not None:
        checked, frozen = bundle.open_bundle(folder, choice=choice)
        _require(checked == entry and _json(frozen) == _json(record))
    return result


def _gallery(identifier, device, root, config):
    from pitchside_ads.models import dino_features

    _require(
        {"gallery", "gallery_sha256", "weights"}
        <= config.keys()
        <= {
            "gallery",
            "gallery_sha256",
            "weights",
            "threshold",
            "margin",
            "batch",
            "excluded_sha256",
            "suggestion",
        }
    )
    manifest = _path(root, config["gallery"])
    digest = config["gallery_sha256"]
    _require(_SHA.fullmatch(digest))
    excluded = config.get("excluded_sha256", [])
    _, refs = read_gallery(str(manifest), digest, excluded)
    _require(bool(refs))
    weights = local_file(_path(root, config["weights"]))
    threshold = config.get("threshold")
    margin = config.get("margin")
    batch = config.get("batch", 8)
    policy = None
    if "suggestion" in config:
        from pitchside_ads.football.plugins.brand_dino import suggestion_policy

        _require(threshold is None and margin is None)
        policy = suggestion_policy(config["suggestion"])
    _require(type(batch) is int and batch > 0)
    _require(
        (threshold is None and margin is None)
        or (
            type(threshold) in (int, float)
            and -1 <= threshold <= 1
            and type(margin) in (int, float)
            and 0 <= margin <= 2
        )
    )
    info = {
        "id": identifier,
        "label": f"品牌图库 · {identifier.removeprefix('gallery:')}",
        "task": "brand",
        "enabled": True,
        "status": "selected",
        "model": "dinov2-small",
        "gallery_sha256": digest,
        "weights_sha256": dino_features.SHA256,
        "revision": dino_features.REVISION,
        "references": len(refs),
        "brands": len({r.brand_id for r in refs}),
        "threshold": threshold,
        "margin": margin,
        "batch": batch,
        "calibrated": False,
        "exclusions_sha256": hashlib.sha256("".join(sorted(set(excluded))).encode()).hexdigest(),
    }
    kwargs = {}
    if device is None:
        info["verification"] = "metadata"
    else:
        _require(
            weights.stat().st_size == dino_features.N_BYTES
            and hash_file(weights) == dino_features.SHA256
        )
        for ref in refs:
            item = local_file(ref.image)
            _require(item.stat().st_nlink == 1 and hash_file(item) == ref.sha256)
        info["device"] = device
        if policy:
            info["suggestion"] = policy
        kwargs = {
            "gallery": str(manifest),
            **({"suggestion": policy} if policy else {}),
            "gallery_sha256": digest,
            "weights": str(weights),
            "device": device,
            "batch": batch,
            "threshold": threshold,
            "margin": margin,
            "excluded_sha256": tuple(excluded),
        }
    return info, kwargs


def _load_brand(kwargs):
    from pitchside_ads.football.plugins.brand_dino import BrandDino

    return BrandDino(**kwargs)


@dataclass(frozen=True)
class LoadedModels:
    board: inference.CalibratedPredictor
    logo: inference.CalibratedPredictor | None
    brand: BrandDino | None
    snapshot: dict
    _check: Callable[[], None] = field(repr=False)

    def verify(self) -> None:
        """Before publishing, recheck settings and the selected model and evidence files."""
        with _checked("任务执行期间模型、图库或校准记录发生变化"):
            self._check()
            for role, runner in (("board", self.board), ("logo", self.logo)):
                record = self.snapshot[role]
                if runner is None:
                    _require(role == "logo" and record is None)
                    continue
                _require(
                    runner.task == record["task"]
                    and runner.threshold == record["threshold"]
                    and _json(runner.params) == _json(record["params"])
                )
                # Some backends only expose the actual device after a positive frame.
                actual = getattr(runner, "device", None)
                if actual is not None and self.snapshot["device"] == "cpu":
                    _require(str(actual) == "cpu")
            if self.brand is not None:
                expected = self.snapshot["brand"]
                observed = self.brand.evidence()
                _require(
                    observed["model_sha256"] == expected["weights_sha256"]
                    and observed.get("suggestion") == expected.get("suggestion")
                    and observed["gallery_pinned"] is True
                    and all(
                        observed[k] == expected[k]
                        for k in (
                            "gallery_sha256",
                            "exclusions_sha256",
                            "revision",
                            "threshold",
                            "margin",
                            "batch",
                            "references",
                            "brands",
                        )
                    )
                )


@dataclass(frozen=True)
class LoadedVoteReview:
    """只提供追加复核用的并集。主模型由原分析链独立加载、推理和核验。"""

    _auxiliary: tuple[LoadedModels, LoadedModels]
    _choice: Path = field(repr=False)
    _evidence: str

    def predict(self, image, primary_raw_mask, visibility):
        from pitchside_ads.eval.board_vote import vote_masks

        _require(visibility is not None and primary_raw_mask.shape == (image.height, image.width))
        masks = [item.board.predict(image, image.size) for item in self._auxiliary]
        return vote_masks(primary_raw_mask, *masks, visibility)["all_union"]

    def evidence(self) -> dict:
        return json.loads(self._evidence)

    def verify(self) -> None:
        with _checked("任务执行期间追加复核选模表或模型发生变化"):
            _require(hash_file(local_file(self._choice)) == self.evidence()["choice_sha256"])
            for item in self._auxiliary:
                item.verify()


class FootballModels:
    """Server-owned model allowlist. Incoming requests can supply exact IDs only."""

    def __init__(self, config_path: Path | None = None):
        self._root = None
        self._bundles = {}
        self._galleries = {}
        location = (
            config_path
            if config_path is not None
            else os.environ.get("PITCHSIDE_FOOTBALL_MODEL_CONFIG")
        )
        if location is not None:
            with _checked("本机足球模型配置无效"):
                path = local_path(str(location))
                raw, _ = _read(path)
                _require(
                    raw.keys() <= {"schema", "bundles", "galleries"}
                    and raw["schema"] == "football-model-sources-v1"
                )
                self._root = path.parent
                for name, mapping in (("bundles", self._bundles), ("galleries", self._galleries)):
                    for key, config in raw.get(name, {}).items():
                        _require(isinstance(config, dict))
                        mapping[check_name(key)] = config

    def _detector(self, identifier, role, device, *, lineage=False):
        with _checked(f"{_NAME[role]}模型不可用，须使用完整且一致的验证记录或受信模型包"):
            _require(isinstance(identifier, str))
            if identifier.startswith("bundle:"):
                config = self._bundles[identifier.removeprefix("bundle:")]
                return _offline(identifier, role, device, self._root, config)
            return _local(identifier, role, device, lineage=lineage)

    def _brand(self, identifier, device):
        if identifier is None:
            status = "not_selected" if self._galleries else "not_configured"
            return {"id": None, "enabled": False, "status": status}, {}
        with _checked("图库或品牌检索权重不可用，请核对受信配置与素材"):
            _require(isinstance(identifier, str) and identifier.startswith("gallery:"))
            config = self._galleries[identifier.removeprefix("gallery:")]
            return _gallery(identifier, device, self._root, config)

    def catalog(self) -> dict:
        """Read lightweight candidate metadata, with no weight reads, ranking or default."""
        rows = {"board": [], "logo": [], "brand": []}
        try:
            root = local_path(str(runs_dir()))
        except WorkspaceError:
            root = None
        for role, stage in _STAGE.items():
            ids = [f"bundle:{name}" for name in self._bundles]
            if root is not None:
                ids.extend(_candidates(root, stage))
            for identifier in sorted(ids):
                try:
                    rows[role].append(self._detector(identifier, role, None).info)
                except ConfigError:
                    continue
        for name in sorted(self._galleries):
            try:
                rows["brand"].append(self._brand(f"gallery:{name}", None)[0])
            except ConfigError:
                continue
        return rows

    def _resolve(self, board, logo, brand, device, *, lineage):
        if not isinstance(device, str) or not re.fullmatch(r"cpu|0|[1-9][0-9]*", device):
            raise ConfigError("设备须为 cpu 或单一显卡编号")
        if logo is None and brand is not None:
            raise ConfigError("使用品牌图库须同时选择标志四角点模型")
        board_model = self._detector(board, "board", device, lineage=lineage)
        logo_model = None if logo is None else self._detector(logo, "logo", device, lineage=lineage)
        brand_info, kwargs = self._brand(brand, device)
        return (
            {
                "board": board_model.info,
                "logo": logo_model.info if logo_model else None,
                "brand": brand_info,
                "device": device,
            },
            board_model,
            logo_model,
            kwargs,
        )

    def snapshot(
        self, *, board: str, logo: str | None = None, brand: str | None = None, device: str = "cpu"
    ) -> dict:
        """Pin only the requested sources and all inference settings before queueing."""
        return self._resolve(board, logo, brand, device, lineage=False)[0]

    def vote_snapshot(self, snapshot: dict, choice_path: str) -> dict:
        """选模表来自服务配置。主模型必须是入选者，复核成员来自同组不同种子。"""
        from pitchside_ads.eval.board_vote import check_member
        from pitchside_ads.eval.football_holdout import verify_choice
        from pitchside_ads.eval.football_selection import SEEDS

        with _checked("追加复核需要匹配的主模型、三种子验证记录和品牌图库"):
            _require(
                snapshot["logo"] is not None
                and snapshot["brand"]["enabled"] is True
                and snapshot["brand"]["references"] > 0
            )
            choice, sha = _read(local_path(choice_path))
            winner, _ = verify_choice(snapshot["board"], choice)
            rows = [r for r in choice["rows"] if r["group"] == winner["group"]]
            _require(winner in rows and sorted(r["seed"] for r in rows) == sorted(SEEDS))
            check_member(snapshot, winner)
            members = [dict(seed=winner["seed"], board=snapshot["board"])]
            for row in sorted(rows, key=lambda r: r["seed"]):
                if row == winner:
                    continue
                name = f"board-seed-{row['seed']}"
                identifier = f"bundle:{name}" if name in self._bundles else row["calibration"]
                member = self.snapshot(board=identifier, device=snapshot["device"])
                check_member(member, row)
                members.append(dict(seed=row["seed"], board=member["board"]))
            return dict(choice_sha256=sha, members=members)

    def load_vote_review(self, snapshot: dict, choice_path: str, pinned: dict) -> LoadedVoteReview:
        """执行前对齐排队时的来源，禁止退回单一模型或临时换用其他权重。"""
        with _checked("追加复核选模表或模型与排队时不一致"):
            current = self.vote_snapshot(snapshot, choice_path)
            _require(_json(current) == _json(pinned))
            extra = []
            public = []
            for index, member in enumerate(current["members"]):
                board = member["board"]
                public.append(
                    {
                        "seed": member["seed"],
                        "weights_sha256": board["weights_sha256"],
                        "calibration_sha256": board["calibration_sha256"],
                    }
                )
                if index:
                    # load() 会再次核对原始训练、验证记录或模型包，并在发布前复查。
                    extra.append(
                        self.load(
                            dict(
                                board=board,
                                logo=None,
                                device=snapshot["device"],
                                brand=self._brand(None, snapshot["device"])[0],
                            )
                        )
                    )
            return LoadedVoteReview(
                (extra[0], extra[1]),
                local_path(choice_path),
                _json(dict(choice_sha256=current["choice_sha256"], members=public)),
            )

    def load(self, snapshot: dict) -> LoadedModels:
        """Recheck selected sources and local validation lineage before loading a runner."""
        with _checked("模型任务快照无效或来源已变化，请重新核对"):
            pinned = _json(snapshot)
            data = json.loads(pinned)
            board = data["board"]["id"]
            logo = None if data["logo"] is None else data["logo"]["id"]
            brand = data["brand"]["id"]
            device = data["device"]
            current, board_model, logo_model, kwargs = self._resolve(
                board, logo, brand, device, lineage=True
            )
            _require(_json(current) == pinned)

        def verify():
            _require(
                _json(current) == pinned
                and _json(self.snapshot(board=board, logo=logo, brand=brand, device=device))
                == pinned
            )

        with _checked("本机预测器不可用，请核对依赖、设备与受信模型"):
            return LoadedModels(
                inference.CalibratedPredictor(
                    board_model.entry, board_model.calibration, device=device
                ),
                inference.CalibratedPredictor(
                    logo_model.entry, logo_model.calibration, device=device
                )
                if logo_model
                else None,
                _load_brand(kwargs) if kwargs else None,
                current,
                verify,
            )

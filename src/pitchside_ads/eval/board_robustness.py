"""栏面分割的固定验证扰动。每次只变换原图，不读取标注选图、选强度或定位遮挡。"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import PIL
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, features

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_text, read_json, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import run_dir, runs_dir
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE, start_run
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.data.core.origin import source_part
from pitchside_ads.eval import board_masks
from pitchside_ads.eval.gate import check_gate
from pitchside_ads.eval.service import METRICS, PREDICTIONS
from pitchside_ads.football.inference import CalibratedPredictor
from pitchside_ads.models.card import MODEL_JSON, read_card

if TYPE_CHECKING:
    import numpy as np

SCHEMA = "soccernet-board-robustness-v1"
STAGE = "mask-robustness"
SEED = 3401
# 亮度倍数、8 位 RGB 噪声标准差、原图模糊半径、JPEG 质量、中心竖条宽度百分比。
_LEVELS = {
    "brightness": (0.5, 0.75, 1.25, 1.5),
    "noise": (4, 12, 24),
    "blur": (1, 2, 4),
    "jpeg": (75, 50, 25),
    "occlusion": (10, 25, 50),
}


def protocol(mode: str) -> dict:
    if mode not in ("quick", "full"):
        raise ConfigError("只接受 quick 或 full")
    cases = [{"kind": "clean", "value": None}]
    for kind, levels in _LEVELS.items():
        for level in levels if mode == "full" else levels[1:2]:
            cases.append({"kind": kind, "value": level})
    return {
        "schema": SCHEMA,
        "part": "val",
        "mode": mode,
        "max_images": 4 if mode == "quick" else None,
        "sample_order": "sorted_id_even_endpoints",
        "device_policy": "cpu" if mode == "quick" else "validation",
        "noise_seed": SEED,
        "noise_generator": "SHA256(seed:id)/PCG64/float32",
        "jpeg_subsampling": "4:2:0",
        "occlusion": "center_vertical_ceil_width_rgb128",
        "cases": cases,
    }


def select_samples(samples, limit):
    """全量按身份排序。快速模式等距选首尾和中间位置，不查询场景和正负。"""
    ordered = sorted(samples, key=lambda s: s.id)
    if not ordered or len({s.id for s in ordered}) != len(ordered):
        raise ConfigError("验证样本为空或身份重复")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ConfigError("抽样上限须为正整数")
    if limit == 1:
        return ordered[:1]
    if limit is None or limit >= len(ordered):
        return ordered
    return [ordered[i * (len(ordered) - 1) // (limit - 1)] for i in range(limit)]


def perturb(
    image: Image.Image, sample_id: str, case: dict
) -> tuple[Image.Image, np.ndarray | None]:
    """独立变换一帧。只为遮挡返回几何区域，所有输出均为原图尺寸。"""
    import numpy as np

    kind, value = case["kind"], case["value"]
    if image.mode != "RGB":
        raise ConfigError("扰动输入须为 RGB")
    if kind == "clean" and value is None:
        return image.copy(), None
    if type(value) not in (int, float) or value not in _LEVELS.get(kind, ()):
        raise ConfigError("扰动种类或强度不在固定协议中")
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(value), None
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=value)), None
    if kind == "jpeg":
        with BytesIO() as buf:
            image.save(buf, format="JPEG", quality=value, subsampling=2, optimize=False)
            buf.seek(0)
            with Image.open(buf) as compressed:
                return compressed.convert("RGB"), None
    if kind == "noise":
        # 每档从相同的标准正态场出发。帧在清单中的位置不参与种子。
        digest = hashlib.sha256(f"{SEED}:{sample_id}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))
        pixels = np.asarray(image)
        noise = rng.standard_normal(pixels.shape, dtype=np.float32)
        noise *= value
        noise += pixels
        np.clip(noise, 0, 255, out=noise)
        np.rint(noise, out=noise)
        return Image.fromarray(noise.astype(np.uint8)), None
    width = (image.width * value + 99) // 100
    left = (image.width - width) // 2
    mask = np.zeros((image.height, image.width), dtype=bool)
    mask[:, left : left + width] = True
    changed = image.copy()
    changed.paste((128, 128, 128), (left, 0, left + width, image.height))
    return changed, mask


def _counts(truth, prediction) -> dict:
    import numpy as np

    hit = int(np.count_nonzero(truth & prediction))
    target = int(np.count_nonzero(truth))
    predicted = int(np.count_nonzero(prediction))
    union = target + predicted - hit
    return {
        "target_pixels": target,
        "predicted_pixels": predicted,
        "intersection": hit,
        "union": union,
        "iou": hit / union if union else None,
    }


def score(
    truth: np.ndarray,
    clean: np.ndarray,
    prediction: np.ndarray,
    occlusion: np.ndarray | None = None,
) -> dict:
    """画质扰动保留原真值。遮挡另算全图可见真值、条内误报和条外同域配对。"""
    import numpy as np

    arrays = [truth, clean, prediction]
    if occlusion is not None:
        arrays.append(occlusion)
    if any(
        not isinstance(a, np.ndarray)
        or a.ndim != 2
        or a.dtype != np.bool_
        or not a.size
        or a.shape != truth.shape
        for a in arrays
    ):
        raise ConfigError("须提供同一原图尺寸的二维布尔掩膜")
    if occlusion is None:
        return {"observed": _counts(truth, prediction)}
    outside = ~occlusion
    visible = truth & outside
    hidden = int(np.count_nonzero(truth & occlusion))
    return {
        "observed": _counts(visible, prediction),
        "paired_clean": _counts(visible, clean & outside),
        "paired_perturbed": _counts(visible, prediction & outside),
        "occluded_pixels": int(np.count_nonzero(occlusion)),
        "hidden_target_pixels": hidden,
        "occluded_fp_pixels": int(np.count_nonzero(prediction & occlusion)),
        "fully_hidden": bool(hidden and not visible.any()),
    }


def _summary(rows: list[dict], baseline: list[dict], kind: str) -> dict:
    observed = board_masks._metrics([r["observed"] for r in rows])
    result = {
        "observed": observed,
        "changed_images": sum(r["changed_pixels"] > 0 for r in rows),
        "changed_pixels": sum(r["changed_pixels"] for r in rows),
    }
    if kind == "clean":
        return result
    if kind == "occlusion":
        before = board_masks._metrics([r["paired_clean"] for r in rows])
        after = board_masks._metrics([r["paired_perturbed"] for r in rows])
        result.update(
            paired_clean=before,
            paired_perturbed=after,
            occluded_pixels=sum(r["occluded_pixels"] for r in rows),
            hidden_target_pixels=sum(r["hidden_target_pixels"] for r in rows),
            occluded_fp_pixels=sum(r["occluded_fp_pixels"] for r in rows),
            hit_images=sum(r["hidden_target_pixels"] > 0 for r in rows),
            fully_hidden_images=sum(r["fully_hidden"] for r in rows),
        )
        domain = "outside_occlusion"
    else:
        before = board_masks._metrics([r["observed"] for r in baseline])
        after = observed
        domain = "original"
    reason = None
    if not any(r["observed"]["target_pixels"] for r in baseline):
        reason = "no_positive"
    elif kind == "occlusion" and not result["hit_images"]:
        reason = "no_target_hit"
    elif not before["positive_images"]:
        reason = "no_visible_target"
    elif not result["changed_images"]:
        reason = "unchanged_input"
    result["comparison"] = {
        "domain": domain,
        "clean_iou": before["global_iou"],
        "perturbed_iou": after["global_iou"],
        "drop_pp": None if reason else 100 * (before["global_iou"] - after["global_iou"]),
        "invalid_reason": reason,
    }
    return result


def summarize(rows: list[dict], cases: list[dict]) -> list[dict]:
    """每档每帧一条；按原始场景分层。总交并比在像素计数求和后计算。"""
    grouped = {(case["kind"], case["value"]): [] for case in cases}
    for row in rows:
        grouped[row["kind"], row["value"]].append(row)
    clean = grouped["clean", None]
    ids = [(r["image"], r["scene"]) for r in clean]
    if not ids or len({sid for sid, _ in ids}) != len(ids):
        raise ConfigError("缺少或重复清洁帧")
    scenes = sorted({scene for _, scene in ids})
    result = []
    for (kind, value), frames in grouped.items():
        if [(r["image"], r["scene"]) for r in frames] != ids:
            raise ConfigError("扰动与清洁帧没有一一配对")
        by_scene = {}
        for scene in scenes:
            selected = [r for r in frames if r["scene"] == scene]
            baseline = [r for r in clean if r["scene"] == scene]
            by_scene[scene] = _summary(selected, baseline, kind)
        result.append(
            {"kind": kind, "value": value, **_summary(frames, clean, kind), "scenes": by_scene}
        )
    return result


def curves(report: dict) -> str:
    """静态验证曲线。统一纵轴，横轴用离散档位。无效比较断线，遮挡不混入画质曲线。"""
    from xml.sax.saxutils import escape

    titles = {
        "brightness": "亮度倍数",
        "noise": "高斯噪声标准差 · RGB 0–255",
        "blur": "高斯模糊半径 · 原图像素",
        "jpeg": "JPEG 质量 · 4:2:0",
    }
    rows = [r for r in report["series"] if r["kind"] in titles]
    drops = [r["comparison"]["drop_pp"] for r in rows if r["comparison"]["drop_pp"] is not None]
    low = min([-0.1, *drops])
    high = max([0.1, *drops])
    clean = report["series"][0]["observed"]
    baseline = 0.0 if clean["positive_images"] else None
    mode = "CPU 小样本检查" if report["mode"] == "quick" else "完整验证"
    ref = report["ref"]
    identity = escape(ref if len(ref) <= 68 else f"{ref[:18]}…{ref[-40:]}")
    metric = "无正帧" if baseline is None else f"原图 IoU {clean['global_iou']:.4f}"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="660" viewBox="0 0 1000 660">',
        f"<title>栏面画质扰动 · {escape(ref)}</title>",
        '<rect width="1000" height="660" fill="#f5f7f8"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#142f45">',
        '<text x="36" y="44" font-size="24" font-weight="bold">栏面画质扰动 · 全局 IoU 下降百分点</text>',
        f'<text x="36" y="74" font-size="13">{mode} · {report["images"]} 帧 · {metric} · {identity}</text>',
    ]
    for i, (kind, title) in enumerate(titles.items()):
        levels = [(r["value"], r["comparison"]["drop_pp"]) for r in rows if r["kind"] == kind]
        pos = sum(value < 1 for value, _ in levels) if kind == "brightness" else 0
        levels.insert(pos, ("原图", baseline))
        parts.extend(
            [
                f'<g transform="translate({36 + i % 2 * 474} {98 + i // 2 * 249})">',
                '<rect width="454" height="230" rx="8" fill="white"/>',
                f'<text x="20" y="33" font-size="17" font-weight="bold">{title}</text>',
            ]
        )
        scale = 116 / (high - low)
        zero = 180 + low * scale
        parts.append(f'<path d="M36 {zero} H418" stroke="#91a2ae" stroke-dasharray="4,3"/>')
        last = None
        marks = []
        for index, (label, drop) in enumerate(levels):
            x = 227 if len(levels) == 1 else 48 + index * 358 / (len(levels) - 1)
            parts.append(
                f'<text x="{x}" y="211" text-anchor="middle" font-size="14">{label}</text>'
            )
            if drop is None:
                parts.append(f'<text x="{x}" y="127" text-anchor="middle" fill="#637683">—</text>')
                last = None
                continue
            y = 180 - (drop - low) * scale
            if last:
                parts.append(f'<path d="M{last} L{x} {y}" stroke="#17736b" stroke-width="2.5"/>')
            last = f"{x} {y}"
            marks.extend(
                [
                    f'<circle cx="{x}" cy="{y}" r="4" fill="#17736b"/>',
                    f'<text x="{x}" y="{y - 10}" text-anchor="middle" font-size="13" stroke="white" stroke-width="4" paint-order="stroke">{drop:.2f}</text>',
                ]
            )
        parts.extend(marks)
        parts.append("</g>")
    parts.append(
        '<text x="36" y="621" font-size="15">虚线为零。负值表示提高，— 表示无法比较。横轴按档位排列。</text>'
        '<text x="36" y="645" font-size="14">各档独立作用于原图，真值和阈值固定。遮挡另见 metrics.json 的同域对照。</text>'
        "</g></svg>\n"
    )
    return "\n".join(parts)


def _contained(root: Path, relative: str) -> Path:
    path = root / relative
    if (
        Path(relative).is_absolute()
        or ".." in Path(relative).parts
        or path.resolve(strict=True) != root.resolve(strict=True) / relative
    ):
        raise ConfigError("归档或样本路径越界，或经过链接")
    return path


def _run(ref: str, stage: str):
    if not isinstance(ref, str) or not RUN_REF.fullmatch(ref) or ref.split("/")[1] != stage:
        raise ConfigError(f"须提供完整的 {stage} 运行引用")
    dataset, _, run_id = ref.split("/")
    folder = run_dir(stage, run_id, dataset)
    _contained(runs_dir(), ref)
    info = read_json(_contained(folder, RUN_FILE))
    if not isinstance(info, dict) or not all(
        isinstance(info.get(key), dict) for key in ("inputs", "summary")
    ):
        raise ConfigError("运行记录缺少输入或摘要")
    if (
        (info["ref"], info["stage"], info["dataset"], info["run_id"])
        != (ref, stage, dataset, run_id)
        or info["status"] != "succeeded"
        or info["error"] is not None
        or any(
            x.get("simulated", False) is not False for x in (info, info["summary"], info["inputs"])
        )
    ):
        raise ConfigError("拒绝身份不符、未成功或模拟的运行")
    return folder, info


def _source(ref: str, verify):
    folder, info = _run(ref, board_masks.STAGE)
    if info["summary"]["part"] != "val" or "calibration" in info["inputs"]:
        raise ConfigError("只接受独立选阈值的 mask-eval 验证记录")
    for name in (METRICS, CONFIG_FILE, PREDICTIONS, "masks"):
        _contained(folder, name)
    frozen = read_json(folder / METRICS)
    model = info["inputs"]["model"]
    if (
        frozen["part"] != "val"
        or frozen["simulated"] is not False
        or frozen["model"] != model
        or frozen["ref"] != ref
        or frozen["thresholds_from"] != ref
        or frozen["geometry"] != "visible_board_mask_union"
        or frozen["task"] != "segment"
        or not frozen.get("predictions_sha256")
        or not frozen.get("masks_fp")
        or hash_file(folder / METRICS) != info["summary"]["metrics_sha256"]
    ):
        raise ConfigError("验证身份、任务、指标或原始归档摘要不符")
    if not isinstance(model, str) or not model.startswith(info["dataset"] + "/"):
        raise ConfigError("训练与验证必须属于同一数据集")
    trained, _ = _run(model, "train")
    _contained(trained, MODEL_JSON)
    card = read_card(trained)
    if card.simulated is not False or card.ref != model:
        raise ConfigError("模型卡为模拟或身份不符")
    _contained(trained, card.weights["best"])

    # 先锁定验证来源和每个路径，才允许核验器解码对应掩膜。
    target = check_gate(model, part="val")
    if target.part != "val" or target.other_data or target.model.dir != trained:
        raise ConfigError("只接受训练所用版本的验证分区")
    labels, identity = board_masks._source(target)
    if any(frozen[k] != v for k, v in identity.items()):
        raise ConfigError("验证来源与模型或数据不一致")
    for sample in target.samples:
        sid = sample.id
        if (
            source_part(sid) != "val"
            or len(sid.split("/")) != 2
            or "\\" in sid
            or ":" in sid
            or not sid.endswith(".png")
        ):
            raise ConfigError("验证样本身份无效")
        _contained(folder, "masks/" + sid)
        _contained(labels.parent, "labels/" + sid)
        _contained(
            target.version.path, (target.images / sid).relative_to(target.version.path).as_posix()
        )
    archive = verify(ref, mask_part="val")
    if (
        archive["ok"] is not True
        or archive["archived_hashes"] is not True
        or archive["part"] != "val"
        or archive["ref"] != ref
        or any(
            archive[k] != frozen[k]
            for k in (
                "model",
                "dataset",
                "dataset_fp",
                "raw_fp",
                "split_fp",
                "weights_sha256",
                "thresholds_from",
                "threshold",
                "device",
                "params",
                "masks_fp",
                "predictions_sha256",
            )
        )
        or archive["metrics_sha256"] != info["summary"]["metrics_sha256"]
        or frozen != read_json(folder / METRICS)
    ):
        raise ConfigError("无法确认完整验证归档")
    return folder, target, labels, frozen, archive


def _rgb(predictor, path: Path, size: tuple[int, int]) -> Image.Image:
    if predictor.decode_rgb is not None:
        frame = predictor.decode_rgb(path)
    else:
        with Image.open(path) as image:
            frame = ImageOps.exif_transpose(image).convert("RGB")
    if frame.mode != "RGB" or frame.size != size:
        raise ConfigError("解码画面与验证原图尺寸或颜色不符")
    return frame


def _measure(predictor, sample, image, truth, scene, archived, plan, archived_device):
    import numpy as np

    rows = []
    expected_device = "cpu" if plan["mode"] == "quick" else archived_device
    original = np.asarray(image)
    clean = None
    for case in plan["cases"]:
        frame, occlusion = perturb(image, sample.id, case)
        rgb = np.asarray(frame)
        prediction = predictor.predict(frame, image.size)
        if predictor.device != expected_device:
            raise ConfigError("实际推理设备与本次协议不一致")
        if case["kind"] == "clean":
            clean = prediction
        counts = score(truth, clean, prediction, occlusion)
        row = {
            **case,
            "image": sample.id,
            "scene": scene,
            "width": sample.width,
            "height": sample.height,
            "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
            "prediction_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
            "changed_pixels": int(np.count_nonzero((original != rgb).any(axis=2))),
            **counts,
        }
        if case["kind"] == "clean":
            delta = int(np.count_nonzero(clean ^ archived))
            if delta and expected_device == archived_device:
                raise ConfigError(f"{sample.id} 的同设备清洁预测未逐像素复现验证归档")
            row["archive_xor_pixels"] = delta
        rows.append(row)
    return rows


def _evaluate(target, labels, folder, samples, predictor, plan, frozen):
    import numpy as np

    rows = []
    for sample in samples:
        image = _rgb(predictor, target.images / sample.id, (sample.width, sample.height))
        truth, scene = board_masks._label(labels / sample.id, sample)
        with Image.open(folder / "masks" / sample.id) as mask:
            if mask.size != image.size or mask.mode != "L":
                raise ConfigError("归档尺寸或掩膜模式不符")
            archived = np.asarray(mask) == 255
        rows.extend(
            _measure(predictor, sample, image, truth, scene, archived, plan, frozen["device"])
        )
    return rows


def _metadata(folder, trained):
    return {
        "validation_run_sha256": hash_file(folder / RUN_FILE),
        "validation_config_sha256": hash_file(folder / CONFIG_FILE),
        "training_run_sha256": hash_file(trained / RUN_FILE),
        "model_card_sha256": hash_file(trained / MODEL_JSON),
    }


def run_study(ref: str, mode: str, *, verify: Callable[..., dict]) -> dict:
    """由入口传入专项归档核验器。抽样也先验完整归档，结束后再核对来源和权重。"""
    import numpy as np

    plan = protocol(mode)
    folder, target, labels, frozen, archive = _source(ref, verify)
    samples = select_samples(target.samples, plan["max_images"])
    sample_ids = [s.id for s in samples]
    dependencies = {
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "jpeg": features.version("jpg"),
        "libjpeg_turbo": features.version("libjpeg_turbo"),
    }
    metadata = _metadata(folder, target.model.dir)
    inputs = {
        **metadata,
        "validation": ref,
        "validation_metrics_sha256": archive["metrics_sha256"],
        "validation_predictions_sha256": archive["predictions_sha256"],
        "validation_masks_fp": archive["masks_fp"],
        "sample_fp": fingerprint_of(sample_ids),
        "protocol_fp": fingerprint_of({"plan": plan, "dependencies": dependencies}),
        **{
            k: archive[k]
            for k in ("model", "dataset", "dataset_fp", "split_fp", "raw_fp", "weights_sha256")
        },
    }
    params = dict(frozen["params"])
    if mode == "quick":
        params["device"] = "cpu"
    config = {
        **inputs,
        "schema": SCHEMA,
        "part": "val",
        "mode": mode,
        "plan": plan,
        "dependencies": dependencies,
        "params": params,
        "threshold": frozen["threshold"],
        "operator": frozen["operator"],
        "calibration_device": frozen["device"],
        "calibration_params": frozen["params"],
        "model_settings": {
            k: frozen[k]
            for k in (
                "task",
                "arch",
                "predictor",
                "imgsz",
                "recipe_fp",
                "training_commit",
                "retina_masks",
                "half",
                "geometry",
                "simulated",
            )
        },
    }
    with start_run(STAGE, dataset=target.version.dataset, config=config) as run:
        for key, value in inputs.items():
            run.add_input(key, value)
        predictor = CalibratedPredictor(
            target.model, frozen, device="cpu" if mode == "quick" else None
        )
        rows = _evaluate(target, labels, folder, samples, predictor, plan, frozen)
        series = summarize(rows, plan["cases"])
        if (
            predictor.params != params
            or predictor.threshold != frozen["threshold"]
            or _metadata(folder, target.model.dir) != metadata
            or verify(ref, mask_part="val") != archive
        ):
            raise ConfigError("推理期间模型、验证归档、数据或参数发生变化")
        mismatch = sum(r.get("archive_xor_pixels", 0) for r in rows)
        summary = {
            "part": "val",
            "mode": mode,
            "device": predictor.device,
            "images": len(samples),
            "inferences": len(rows),
            "clean_global_iou": series[0]["observed"]["global_iou"],
            "archive_xor_pixels": mismatch,
            "same_device": predictor.device == frozen["device"],
            "validation_replayed": mode == "full" and not mismatch,
        }
        report = {
            **config,
            **summary,
            "ref": run.ref,
            "validation_images": len(target.samples),
            "sample_ids": sample_ids,
            "series": series,
        }
        records = run.path("frames.jsonl")
        chart = run.path("curves.svg")
        write_jsonl(records, rows)
        atomic_write_text(chart, curves(report))
        report.update(frames_sha256=hash_file(records), curves_sha256=hash_file(chart))
        write_json(run.path(METRICS), report)
        run.summary.update(**summary, metrics_sha256=hash_file(run.dir / METRICS))
        return {"ok": True, "ref": run.ref, **run.summary}

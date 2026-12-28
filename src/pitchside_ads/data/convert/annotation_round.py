"""获准训练图片的预标与复核。建议、人工结果与正式发布相互分离。"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import atomic_write_bytes, write_json
from pitchside_ads.common.fingerprint import canonical_json, hash_file
from pitchside_ads.data.convert.exchange import box_from_vertices, check_export
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.fingerprints import dataset_fingerprint
from pitchside_ads.data.core.model import Box, Obj
from pitchside_ads.eval.metrics import iou
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export_verify import DIGEST, digest, linked
from pitchside_ads.football.feedback import read_pool
from pitchside_ads.models.catalog import find_model, verify_weights
from pitchside_ads.models.predictor import load_predictor


def _check(value, why):
    if not value:
        raise ConfigError(why)


def _image(pool, row):
    file = pool / "images" / row["id"]
    data = file.read_bytes()
    _check(hashlib.sha256(data).hexdigest() == row["original_sha256"], "待标图已被替换")
    return data


def _detector(name):
    entry = find_model(name)
    _check(
        entry.card.task == "detect"
        and entry.card.simulated is False
        and entry.card.classes
        and len(set(entry.card.classes)) == len(entry.card.classes)
        and all(c.strip() for c in entry.card.classes)
        and not linked(entry.weights)
        and entry.weights.resolve().is_relative_to(entry.dir.resolve())
        and not verify_weights(entry),
        "只能使用归档完整的本地水平框检测器",
    )
    sha = hash_file(entry.weights)
    runner = load_predictor(entry, device="cpu", conf=0.05)
    _check(sha == hash_file(entry.weights), "加载期间模型权重发生变化")
    return runner, {
        "ref": entry.card.ref,
        "weights_sha256": sha,
        "dataset": entry.card.dataset,
        "classes": list(entry.card.classes),
        "device": "cpu",
        "conf": 0.05,
    }


def _prediction(pool, row, runner, model):
    if runner is None:
        predictions = []
        for proposal in row["proposals"]:
            quad = tuple(proposal["quad"])
            score = proposal["score"]
            _check(
                type(score) in (int, float)
                and 0 <= score <= 1
                and all(
                    type(value) in (int, float)
                    and 0 <= value <= (row["width"] if i % 2 == 0 else row["height"])
                    for i, value in enumerate(quad)
                ),
                "原报告预标分数或四角越界",
            )
            obj = Obj("logo", box_from_vertices(quad, row["id"]), polygons=(quad,))
            predictions.append((obj, score))
        return predictions
    with Image.open(BytesIO(_image(pool, row))) as im:
        output = runner.predict([im.convert("RGB")])
    _check(len(output) == 1, "预测器返回的帧数不一致")
    predictions = []
    for det in output[0]:
        x1, y1, x2, y2 = det.box
        _check(
            det.cls in model["classes"]
            and 0 <= det.score <= 1
            and 0 <= x1 < x2 <= row["width"]
            and 0 <= y1 < y2 <= row["height"],
            "预测类别、分数或几何无效",
        )
        predictions.append((Obj(det.cls, Box(*det.box)), det.score))
    return predictions


def _shape(obj, width, height):
    result = {
        "original_width": width,
        "original_height": height,
        "image_rotation": 0,
        "to_name": "image",
    }
    if obj.polygons:
        points = obj.polygons[0]
        coords = [
            [x * 100 / width, y * 100 / height]
            for x, y in zip(points[::2], points[1::2], strict=True)
        ]
        return {
            **result,
            "from_name": "quad",
            "type": "polygonlabels",
            "value": {"points": coords, "polygonlabels": [obj.cls]},
        }
    x1, y1, x2, y2 = obj.box.to_list()
    return {
        **result,
        "from_name": "box",
        "type": "rectanglelabels",
        "value": {
            "x": 100 * x1 / width,
            "y": 100 * y1 / height,
            "width": 100 * (x2 - x1) / width,
            "height": 100 * (y2 - y1) / height,
            "rotation": 0,
            "rectanglelabels": [obj.cls],
        },
    }


def _data(round_id, arm, row):
    return {
        "image": "/data/local-files/?d=" + row["id"],
        "original_sha256": row["original_sha256"],
        "arm": arm,
        "round_id": round_id,
    }


def _task(plan, arm, row, round_id):
    suggestions = plan["proposals"][row["id"]]
    results = [
        {**_shape(Obj.from_dict(p["object"]), row["width"], row["height"]), "score": p["score"]}
        for p in suggestions
    ]
    model = {"model_version": plan["model"]["ref"], "result": results}
    return {"data": _data(round_id, arm, row), "annotations": [], "predictions": [model]}


def _separate(target, *inputs):
    _check(
        not target.as_posix().startswith("//") and not linked(target.parent), "需要本机独立输出目录"
    )
    _check(
        all(not target.resolve().is_relative_to(p.resolve()) for p in inputs),
        "输出目录须独立于证据与原始数据",
    )


def propose(
    pool: Path,
    target: Path,
    *,
    pool_sha256: str,
    budget: int,
    seed: int = 42,
    model: str | None = None,
) -> dict:
    """保持人工标注为空。两组由完全相同的候选及预算产生。"""
    _separate(target, pool)
    body = read_pool(pool, pool_sha256=pool_sha256)
    rows = {x["id"]: x for x in body["items"]}
    _check(
        type(budget) is int and 0 < budget <= len(rows) and type(seed) is int,
        "预算必须为可用图片数量以内的正整数，种子须为整数",
    )
    if model is None:
        runner, metadata = (
            None,
            {
                "ref": "reviewed-report-obb",
                "classes": ["logo"],
                "source_manifests": sorted(body["sources"]),
            },
        )
    else:
        runner, metadata = _detector(model)
    proposals, uncertainty = {}, {}
    for name, row in rows.items():
        pairs = _prediction(pool, row, runner, metadata)
        proposals[name] = [{"score": score, "object": obj.to_dict()} for obj, score in pairs]
        uncertainty[name] = max((1 - abs(2 * score - 1) for _, score in pairs), default=0.0)
    order = sorted(rows)
    random.Random(seed).shuffle(order)
    active = sorted(order, key=uncertainty.get, reverse=True)[:budget]
    arms = {"active": active, "random": order[:budget]}
    overlap = len(set(active).intersection(arms["random"]))
    plan = {
        "schema": "football-annotation-v1",
        "pool_sha256": pool_sha256,
        "model": metadata,
        "budget": budget,
        "seed": seed,
        "uncertainty": uncertainty,
        "proposals": proposals,
        "arms": arms,
        "overlap": overlap,
    }
    round_id = digest(plan)
    with new_output(target) as stage:
        for arm, names in arms.items():
            tasks = []
            for name in names:
                atomic_write_bytes(stage / arm / "images" / name, _image(pool, rows[name]))
                tasks.append(_task(plan, arm, rows[name], round_id))
            write_json(stage / arm / "tasks.json", tasks)
        write_json(stage / "plan.json", plan)
        return {"plan_sha256": hash_file(stage / "plan.json"), "budget": budget, "overlap": overlap}


def _json(path, pin=None):
    _check(
        not path.as_posix().startswith("//") and not linked(path) and path.is_file(),
        "需要本机独立 JSON 文件",
    )
    raw = path.read_bytes()
    if pin is not None:
        _check(hashlib.sha256(raw).hexdigest() == pin, "选图计划摘要不一致")

    def unique(pairs):
        values = dict(pairs)
        _check(len(values) == len(pairs), "复核 JSON 中有重复字段")
        return values

    try:
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    except ValueError:
        raise ConfigError("复核 JSON 无效") from None


def _manual(file, folder, plan, arm, rows, pool):
    tasks = _json(file)
    _check(isinstance(tasks, list) and len(tasks) == len(rows), "人工提交须覆盖选中的每张图片")
    seen = set()
    round_id = digest(plan)
    for task in tasks:
        _check(isinstance(task, dict) and isinstance(task.get("data"), dict), "缺少人工任务身份")
        data = task["data"]
        uri = data.get("image")
        name = uri.removeprefix("/data/local-files/?d=") if isinstance(uri, str) else None
        _check(
            isinstance(name, str)
            and name in rows
            and name not in seen
            and data == _data(round_id, arm, rows[name]),
            "人工任务重复或不属于本轮、当前组及原图",
        )
        seen.add(name)
        atomic_write_bytes(folder / "images" / name, _image(pool, rows[name]))
    write_json(folder / "annotations.json", tasks)
    source = READERS.get("label_studio")(folder, missing_label="unlabeled")
    _check(
        len(source.samples) == len(rows) and all(s.status != "unlabeled" for s in source.samples),
        "没有完整人工提交，不能把预标或空任务作为训练标签",
    )
    check_export(source.samples, tuple(plan["model"]["classes"]))
    for sample in source.samples:
        decision = source.decisions[sample.id]
        _check(
            _time(decision) >= datetime.fromisoformat(decision["created_at"]),
            "修改时间早于创建时间",
        )
        _check(len(set(sample.objects)) == len(sample.objects), "人工提交含完全相同的重复框")
        for obj in sample.objects:
            x, y, u, v = obj.box.to_list()
            _check(0 <= x < u <= sample.width and 0 <= y < v <= sample.height, "人工框越出原图")
    return source


def _overlap(left, right):
    return iou(left.box.to_list(), right.box.to_list())


def _suspects(predictions, prior, final, threshold, minimum):
    available = {
        j
        for j, obj in enumerate(final)
        if not any(obj.cls == old.cls and _overlap(obj, old) >= minimum for old in prior)
    }
    issues = []
    for i, prediction in sorted(enumerate(predictions), key=lambda pair: -pair[1]["score"]):
        if prediction["score"] < threshold:
            continue
        proposed = Obj.from_dict(prediction["object"])
        nearby = [x for x in prior if _overlap(proposed, x) >= minimum]
        if any(obj.cls == proposed.cls for obj in nearby):
            continue
        candidates = [
            (j, _overlap(proposed, final[j]))
            for j in sorted(available)
            if final[j].cls == proposed.cls
        ]
        best, similarity = max(candidates, key=lambda item: item[1], default=(None, 0.0))
        if similarity < minimum:
            best = None
        else:
            available.remove(best)
        issues.append(
            {
                "proposal_index": i,
                "proposal": prediction,
                "manual_index": best,
                "reason": "class_conflict" if nearby else "high_score_unmatched",
            }
        )
    return issues


def _edit_counts(proposals, final):
    before = Counter(canonical_json(p["object"]) for p in proposals)
    after = Counter(canonical_json(obj.to_dict()) for obj in final)
    return {
        "changed": before != after,
        "retained": (before & after).total(),
        "removed": (before - after).total(),
        "added": (after - before).total(),
    }


def _train(sample):
    return replace(sample, id="train/" + sample.id)


def _sanitize(sample, decision):
    results = [_shape(obj, sample.width, sample.height) for obj in sample.objects]
    ann = {
        k: decision[k]
        for k in ("completed_by", "created_at", "updated_at")
        if decision.get(k) is not None
    }
    ann.update(id=decision["annotation_id"], result=results)
    return {"data": {"image": sample.id}, "annotations": [ann]}


def _time(choice):
    return datetime.fromisoformat(choice.get("updated_at") or choice["created_at"])


def _report(plan, arm, rows, current, earlier, score, minimum):
    old = {s.id: s for s in (earlier or current).samples}
    issues, counts, games = [], Counter(), {}
    for sample in current.samples:
        name = sample.id
        if earlier is not None:
            _check(
                _time(current.decisions[name]) >= _time(earlier.decisions[name]),
                "复核时间早于原人工提交",
            )
        proposals = plan["proposals"][name]
        counts.update(_edit_counts(proposals, sample.objects))
        for item in _suspects(proposals, old[name].objects, sample.objects, score, minimum):
            issues.append({"sample_id": name, **item})
        alias = name.split("/")[0]
        games[alias] = rows[name]["match_id"]
    found = sum(
        item["manual_index"] is not None and item["reason"] == "high_score_unmatched"
        for item in issues
    )
    n = len(current.samples)
    return {
        "schema": "football-review-result-v1",
        "pool_sha256": plan["pool_sha256"],
        "round_id": digest(plan),
        "model": plan["model"],
        "arm": arm,
        "images": n,
        "games": games,
        "reviewed": current.decisions,
        "baseline": earlier.decisions if earlier is not None else None,
        "baseline_fingerprint": dataset_fingerprint(map(_train, earlier.samples))
        if earlier is not None
        else None,
        "dataset_fingerprint": dataset_fingerprint(map(_train, current.samples)),
        "changed_images": counts["changed"],
        "changed_ratio": counts["changed"] / n,
        "retained_objects": counts["retained"],
        "added_objects": counts["added"],
        "removed_objects": counts["removed"],
        "score_threshold": score,
        "iou_threshold": minimum,
        "suspects": issues,
        "recovered": found if earlier is not None else None,
    }


def review(
    pool: Path,
    plan_dir: Path,
    target: Path,
    *,
    plan_sha256: str,
    arm: str,
    submitted: Path,
    baseline: Path | None = None,
    score: float = 0.8,
    min_iou: float = 0.5,
) -> dict:
    """重新核对人工标注及原图并写出训练候选来源。不会注册版本或触发训练。"""
    from tempfile import TemporaryDirectory

    _separate(target, pool, plan_dir)
    _check(
        type(score) in (float, int)
        and 0 <= score <= 1
        and type(min_iou) in (float, int)
        and 0 < min_iou <= 1,
        "疑点阈值无效",
    )
    _check(
        arm in ("active", "random") and isinstance(plan_sha256, str) and len(plan_sha256) == 64,
        "需指定当前组与已固定的计划摘要",
    )
    plan = _json(plan_dir / "plan.json", plan_sha256)
    _check(plan["schema"] == "football-annotation-v1", "不支持的选图计划")
    body = read_pool(pool, pool_sha256=plan["pool_sha256"])
    selected = set(plan["arms"][arm])
    rows = {r["id"]: r for r in body["items"] if r["id"] in selected}
    _check(len(rows) == len(selected) == plan["budget"] > 0, "选图计划与获准样本不符")
    issued = plan_dir / arm
    _check(
        not linked(plan_dir) and not linked(issued) and not linked(issued / "images"),
        "签发目录不能为链接",
    )
    for name, row in rows.items():
        file = issued / "images" / name
        _check(
            not linked(file)
            and not linked(file.parent)
            and file.is_file()
            and hash_file(file) == row["original_sha256"],
            "签发给人工的图片已改变或缺失",
        )
    with new_output(target) as stage:
        with TemporaryDirectory(dir=stage) as temporary:
            work = Path(temporary)
            current = _manual(submitted, work / "final", plan, arm, rows, pool)
            prior = (
                None
                if baseline is None
                else _manual(baseline, work / "prior", plan, arm, rows, pool)
            )
            report = _report(plan, arm, rows, current, prior, score, min_iou)
            report["plan_sha256"] = plan_sha256
            folder = stage / "source"
            cleaned = []
            for sample in current.samples:
                train = _train(sample)
                atomic_write_bytes(folder / "images" / train.id, _image(pool, rows[sample.id]))
                cleaned.append(_sanitize(train, current.decisions[sample.id]))
            write_json(folder / "annotations.json", cleaned)
            replay = READERS.get("label_studio")(folder, missing_label="unlabeled")
            _check(
                dataset_fingerprint(replay.samples) == report["dataset_fingerprint"],
                "人工结果写出后不一致",
            )
        write_json(stage / "review.json", report)
        return report


def _stats(row):
    tp, fp, fn = row["tp"], row["fp"], row["fn"]
    return {
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "fp": fp,
        "fp_per_1000": 1000 * fp / row["images"],
    }


def _delta(base, after):
    return {
        "f1_change": after["f1"] - base["f1"] if base["f1"] is not None else None,
        "fp_decrease": base["fp"] - after["fp"],
        "fp_per_1000_decrease": base["fp_per_1000"] - after["fp_per_1000"],
    }


def compare(plan_dir: Path, table: Path, target: Path, *, plan_sha256: str) -> dict:
    """只复算手工登记的同口径验证计数，不运行模型也不认证实验真实性。"""
    _separate(target, plan_dir)
    _check(isinstance(plan_sha256, str) and len(plan_sha256) == 64, "需指定计划摘要")
    plan = _json(plan_dir / "plan.json", plan_sha256)
    _check(
        plan["schema"] == "football-annotation-v1"
        and type(plan["budget"]) is int
        and plan["budget"] > 0,
        "无效选图计划",
    )
    _check(
        not table.as_posix().startswith("//") and not linked(table) and table.is_file(),
        "需要本机独立验证计数表",
    )
    pin = hash_file(table)
    body = _json(table, pin)
    _check(
        body.get("schema") == "football-validation-counts-v1"
        and body.get("plan_sha256") == plan_sha256,
        "验证计数未关联本轮计划",
    )
    kinds = {
        "selection": ("active", "random"),
        "correction": ("corrected",),
        "feedback": ("feedback",),
    }
    kind, rows = body.get("kind"), body.get("records")
    _check(
        kind in kinds and isinstance(rows, dict) and set(rows) == {"base", *kinds[kind]},
        "对照组不完整",
    )
    budget = plan["budget"]
    _check(kind != "selection" or plan["overlap"] < budget, "两组选图完全相同，无法对照选图策略")
    fields = (
        "validation_sha256",
        "recipe_sha256",
        "base_train_sha256",
        "class",
        "geometry",
        "threshold",
        "iou",
        "images",
        "seed",
    )
    for name, row in rows.items():
        _check(
            isinstance(row, dict)
            and row.get("part") == "val"
            and row.get("simulated") is False
            and all(
                isinstance(row.get(k), str) and row[k].strip() and row[k] == row[k].strip()
                for k in ("training_run", "evaluation_run", "training_version")
            )
            and all(
                isinstance(row.get(k), str) and DIGEST.fullmatch(row[k])
                for k in (
                    "validation_sha256",
                    "recipe_sha256",
                    "base_train_sha256",
                    "metrics_sha256",
                )
            ),
            "需要具备版本、运行编号和独立摘要的非模拟验证记录",
        )
        _check(
            row.get("class") in plan["model"]["classes"]
            and row.get("geometry") in ("box", "quad")
            and type(row.get("seed")) is int
            and type(row.get("threshold")) in (int, float)
            and 0 <= row["threshold"] <= 1
            and type(row.get("iou")) in (int, float)
            and 0 < row["iou"] <= 1
            and all(
                type(row.get(k)) is int and row[k] >= 0
                for k in ("tp", "fp", "fn", "images", "budget")
            )
            and row["images"] > 0
            and row["budget"] == (0 if name == "base" and kind != "correction" else budget),
            "类别、几何、阈值、帧数、计数或标注预算不匹配",
        )
    base = rows["base"]
    _check(
        all(
            all(row[k] == base[k] for k in fields)
            and row["tp"] + row["fn"] == base["tp"] + base["fn"]
            for row in rows.values()
        ),
        "验证集、真实目标数、配方、训练种子或计数口径不一致",
    )
    _check(
        all(
            len({row[k] for row in rows.values()}) == len(rows)
            for k in ("training_run", "evaluation_run", "training_version", "metrics_sha256")
        ),
        "训练或验证记录被重复引用",
    )
    stats = {name: _stats(row) for name, row in rows.items()}
    changes = {name: _delta(stats["base"], stats[name]) for name in kinds[kind]}
    if kind == "selection":
        changes["active_vs_random"] = _delta(stats["random"], stats["active"])
    result = {
        "schema": "football-validation-deltas-v1",
        "plan_sha256": plan_sha256,
        "table_sha256": pin,
        "kind": kind,
        "overlap": plan["overlap"],
        "records": rows,
        "stats": stats,
        "changes": changes,
        "independently_verified": False,
    }
    with new_output(target) as stage:
        write_json(stage / "comparison.json", result)
    return result

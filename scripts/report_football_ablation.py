"""从清单逐一读取验证档案和训练元数据。无训练、模型加载、数据集扫描和测试权限。"""

from __future__ import annotations

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import click
import select_football as selector
from verify_football_eval import _check, _quads, _run, _same, _sweep

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import AREAS, get_workspace
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.eval import board_masks, football_ablation, logo_obb
from pitchside_ads.eval.football_selection import (
    BOARD_GROUPS,
    CONTEXT_GROUPS,
    PARENT_GROUPS,
    PROTOTYPE_GROUPS,
    SEEDS,
    context_conditions,
)
from pitchside_ads.eval.metrics import IOU_THRESHOLDS
from pitchside_ads.eval.service import METRICS, PREDICTIONS
from pitchside_ads.football.bundle import new_output
from pitchside_ads.models import board_context, board_union
from pitchside_ads.train.recipe import load_recipe
from pitchside_ads.train.trainers.yolo import valid_logo_validation

# 取自 docs/soccernet-training.md 和 docs/exposure-training.md。
FINGERPRINTS = {
    "board": (
        "fp1:sha256:b4d7620c46f3d95d4d1d10241a92e2853d272a5d050750006828f52e5001b242",
        "fp1:sha256:19f9c0109eeb819319daa93c75508759eb915cc625ee93439679b5dcc7c0e63c",
    ),
    "logo": (
        "fp1:sha256:ca07ffcf567c8d5fbe45eefe3437f7836ac4d4861013cd469fab2709e3b6f696",
        "fp1:sha256:232c9c59002ae02295b19554a7327704a0abd6eb5ed091c1864dfbd064611553",
    ),
}
SHA = re.compile("[0-9a-f]{64}")
FP = re.compile("fp1:sha256:[0-9a-f]{64}")
GRID = [i / 20 for i in range(1, 20)]


def _manifest(data):
    _check(
        isinstance(data, dict) and set(data) in ({"task", "groups"}, {"task", "groups", "hflip"}),
        "仅接受 task、groups 及可选的 hflip",
    )
    task, groups = data["task"], data["groups"]
    _check(isinstance(task, str) and task in selector.DATA, "task 需要 board 或 logo")
    version, stage, order = selector.DATA[task]
    _check(isinstance(groups, dict) and set(groups) <= set(order), "未知实验组")
    _check(
        tuple(g for _, names in football_ablation.STAGES[task] for g in names) == order,
        "组序与实验协议不一致",
    )
    _check("hflip" not in data or task == "board", "标志定位不能加入镜像组")
    refs = set()
    prefix = f"{version.split('@')[0]}/{stage}/"
    for group, entries in (groups | ({"hflip": data["hflip"]} if "hflip" in data else {})).items():
        _check(
            isinstance(entries, list) and len(entries) <= len(SEEDS), f"{group} 需要至多三个引用"
        )
        for ref in entries:
            _check(
                isinstance(ref, str)
                and RUN_REF.fullmatch(ref)
                and ref.startswith(prefix)
                and ref.isascii()
                and ref not in refs,
                f"{group} 的验证引用重复或格式错误",
            )
            refs.add(ref)
    return task


def _file(folder, name):
    path = folder / name
    _check(
        path.resolve() == path and not path.is_symlink() and path.is_file(),
        f"缺失或重定向的归档文件 {path}",
    )
    return path


def _read_config(ref, dataset, stage):
    folder = selector._folder(ref, dataset, stage)
    return folder, read_yaml(_file(folder, CONFIG_FILE))


def _metadata(folder, ref, stage):
    _file(folder, RUN_FILE)
    _, info = _run(ref, (stage,))
    code = info["code"]
    _check(
        code["dirty"] is False
        and re.fullmatch("[0-9a-f]{7,64}", code["git_commit"])
        and re.fullmatch("sha256:[0-9a-f]{64}", code["lock"]),
        "提交或依赖锁记录无效",
    )
    return info


def _instance_plan(task, group, config):
    """只核对仓库配方与登记覆盖项。避免导入 Ultralytics 时初始化用户配置。"""
    framework = config["framework"]
    if task == "board":
        name = "football-board-sn-boundary" if group == "boundary" else "football-board-sn"
        ratio = framework["mask_ratio"]
        _check(
            type(ratio) is int and ratio in (2, 4) and group in (f"ratio{ratio}", "boundary"),
            "实例掩膜倍率不符",
        )
        extra = {"mask_ratio": ratio}
    else:
        name = "football-logo-ee"
        if group.startswith("strip"):
            name += "-strip-window" if "_window_" in group else "-strip"
        if group.endswith("_n8"):
            name += "-n8"
        _check(valid_logo_validation(framework), "标志验证分区或训练采样量不符")
        extra = {
            "degrees": 0.0 if group.startswith("default") else 20.0,
            "nbs": 8 if group.endswith("_n8") else 64,
            "mosaic": 1.0,
            "close_mosaic": 10,
        }
    expected = load_recipe(name).to_dict()
    recipe_fp = fingerprint_of(expected)
    if group in PROTOTYPE_GROUPS:
        expected["trainer"]["params"]["logo_prototype"] = True
    fields = expected["framework"] | extra | {"seed": framework["seed"]}
    # 训练器还会写入完全展开的默认参数。未在配方中列出的参数取组内去种子摘要核对。
    expected["framework"] = framework | fields
    _same(config, expected, "实例或标志配方")
    arch = Path(expected["trainer"]["params"]["model"]).stem
    return recipe_fp, arch, "ultralytics"


def _training(task, group, model, info):
    version = selector.DATA[task][0]
    dataset = version.split("@")[0]
    _check(isinstance(model, str) and model.isascii(), "无效训练引用")
    folder, config = _read_config(model, dataset, "train")
    train = _metadata(folder, model, "train")
    inputs, summary = train["inputs"], train["summary"]
    settings = config["framework"]
    seed = settings["seed"]
    _check(type(seed) is int and seed in SEEDS, f"{model} 的训练种子无效")
    normalized = {**config, "framework": {k: v for k, v in settings.items() if k != "seed"}}
    params = config["trainer"]["params"]
    parent = None
    if group in PARENT_GROUPS:
        parent = {key: params[key] for key in ("parent", "parent_sha256")}
        _check(inputs["parent_sha256"] == parent["parent_sha256"], "父权重摘要不符")
        normalized["trainer"] = {
            **config["trainer"],
            "params": {k: v for k, v in params.items() if k not in parent},
        }
    if task == "logo" or group in BOARD_GROUPS[:3]:
        recipe_fp, arch, predictor = _instance_plan(task, group, config)
    else:
        expected, recipe_fp = selector._recipe(group, seed, None, parent=parent)
        _same(config, expected, "稠密训练配方")
        if group in CONTEXT_GROUPS:
            context = context_conditions(group)
            _check(inputs.get("semantic_sha256") == context["semantic_sha256"], "语义模型摘要不符")
            arch = board_context.context_arch(context["phase"], context["fusion"])
            predictor = "board-context"
        else:
            arch = board_union.PHASE_ARCH if settings.get("phase") else board_union.ARCH
            predictor = "board-union"
    _check(
        inputs["dataset"] == config["dataset"] == version
        and inputs["dataset_fp"] == FINGERPRINTS[task][0]
        and inputs["recipe_fp"] == recipe_fp
        and inputs["pretrained_sha256"] == selector.INITIAL[task]
        and summary["arch"] == arch
        and summary["trainer"] == config["trainer"]["name"]
        and summary["tracking"] == "finished"
        and re.fullmatch("[0-9a-f]{32}", train["mlflow_run"])
        and info["code"]["lock"] == train["code"]["lock"],
        f"{model} 的训练来源、配方、模型或依赖不一致",
    )
    return {
        "seed": seed,
        "imgsz": settings["imgsz"],
        "model": model,
        "arch": arch,
        "predictor": predictor,
        "training_commit": train["code"]["git_commit"],
        "validation_commit": info["code"]["git_commit"],
        "mlflow_run": train["mlflow_run"],
        "lock": train["code"]["lock"],
        "recipe_fp": recipe_fp,
        "mask_ratio": settings.get("mask_ratio") if task == "board" else None,
        "group_config_fp": fingerprint_of(normalized),
        "config_fp": fingerprint_of(config),
        **(parent or {}),
    }


def _config(task, group, config, info, train, mirror):
    dataset_fp, split_fp = FINGERPRINTS[task]
    inputs = info["inputs"]
    expected = {
        **{k: train[k] for k in ("model", "arch", "predictor", "imgsz", "recipe_fp")},
        "weights_sha256": inputs["weights_sha256"],
        "dataset": selector.DATA[task][0],
        "dataset_fp": dataset_fp,
        "split_fp": split_fp,
        "part": "val",
        "half": False,
        "operator": ">=",
        "params": selector._validation_params(task, group) | ({"hflip": True} if mirror else {}),
    }
    _check(SHA.fullmatch(expected["weights_sha256"]), "权重摘要无效")
    if task == "board":
        _check(FP.fullmatch(inputs["raw_fp"]), "原始数据指纹无效")
        expected.update(
            schema=board_masks.SCHEMA,
            raw_fp=inputs["raw_fp"],
            training_commit=train["training_commit"],
            thresholds=GRID,
            retina_masks=group in BOARD_GROUPS[:3],
        )
        keys = ("schema", "part", "dataset", "split_fp", "params", "thresholds")
        comparable = fingerprint_of({k: expected[k] for k in keys})
    else:
        _check(config["games"]["val"] == ["12094", "156661"], "验证比赛分组不符")
        expected.update(
            task="obb",
            simulated=False,
            geometry=logo_obb.GEOMETRY,
            iou_thresholds=list(IOU_THRESHOLDS),
            games=config["games"],
        )
        keys = ("geometry", "dataset", "split_fp", "part", "params")
        comparable = fingerprint_of([expected[k] for k in keys])
    _same(config, expected, "验证配置、模型、几何或评估参数")
    keys = ("model", "weights_sha256", "dataset", "dataset_fp", "split_fp")
    if task == "board":
        keys += ("raw_fp",)
    _same(inputs, {k: expected[k] for k in keys} | {"comparable": comparable}, "验证输入或比较指纹")
    return {
        **expected,
        "ref": info["ref"],
        "thresholds_from": info["ref"],
        "device": "cuda:0",
        "comparable": comparable,
    }


def _board(rows, report):
    _check(
        len(rows) == 100
        and Counter(r["scene"] for r in rows) == {"board+net+occlusion": 56, "board+occlusion": 44},
        "栏面验证场景或图数不符",
    )
    sizes, truth = [], []
    for row in rows:
        sid = row["image"]
        target, pred, hit = (row[k] for k in ("target_pixels", "predicted_pixels", "intersection"))
        area = 1920 * 1080
        _check(
            re.fullmatch(r"valid/[0-9]+\.png", sid)
            and all(type(x) is int for x in (target, pred, hit))
            and target > 0
            and 0 <= hit <= min(target, pred)
            and target + pred - hit <= area,
            "栏面验证帧编号或交并像素异常",
        )
        union = target + pred - hit
        _same(
            row,
            {
                "image": sid,
                "scene": row["scene"],
                "target_pixels": target,
                "predicted_pixels": pred,
                "intersection": hit,
                "union": union,
                "iou": hit / union,
            },
            sid,
        )
        sizes.append((target, area))
        truth.append((sid, row["scene"], target))
    result = {"threshold": report["threshold"], **board_masks._metrics(rows)}
    _sweep(report, result, sizes=sizes)
    extra = {
        "geometry": "visible_board_mask_union",
        "task": "segment",
        "simulated": False,
        "selection": "max(global_iou, threshold)",
        "sweep": report["sweep"],
        "scenes": board_masks._by_scene(rows),
    }
    return result, extra, truth


def _logo(rows, report):
    samples, truth = [], []
    for row in rows:
        sid = row["image"]
        _check(re.fullmatch(r"val/([0-9]+)/\1_[0-9]+_[0-9]+\.png", sid), "标志验证帧路径异常")
        objects = []
        for target in row["ground_truth"]:
            _check(
                target["ignored"] is False and all(type(x) in (int, float) for x in target["quad"]),
                "标志真值不是有效四角标注",
            )
            objects.append(
                SimpleNamespace(
                    cls="logo", polygons=(target["quad"],), difficult=False, crowd=False
                )
            )
        samples.append(SimpleNamespace(id=sid, objects=objects))
        truth.append((sid, row["ground_truth"]))
    _check(
        len(rows) == 13
        and sum(len(s.objects) for s in samples) == 33
        and sorted({logo_obb._game_id(s.id) for s in samples}) == report["games"]["val"],
        "标志验证比赛、图数或真值数不符",
    )
    result, extra = _quads(SimpleNamespace(part="val", samples=samples), rows, report)
    return result, extra, truth


def _measure(task, scores):
    primary, secondary = football_ablation.SCORES[task]
    if task == "board":
        tp, fp, fn = (
            scores[k] for k in ("intersection", "false_positive_pixels", "false_negative_pixels")
        )
        precision, recall = scores["pixel_precision"], scores["pixel_recall"]
    else:
        tp, fp, fn = (scores[k] for k in ("tp", "fp", "fn"))
        precision, recall = scores["precision"], scores["recall"]
    return dict(
        primary=scores[primary],
        secondary=scores[secondary],
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        images=scores["images"],
        targets=tp + fn,
    )


def _failures(task, rows):
    for row in rows:
        if task == "board":
            scene = row["scene"]
            tp = row["intersection"]
            fp, fn = row["predicted_pixels"] - tp, row["target_pixels"] - tp
        else:
            scene = logo_obb._game_id(row["image"])
            tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
        if fp or fn:
            yield dict(scene=scene, image=row["image"], tp=tp, fp=fp, fn=fn)


def _archive(task, group, ref, *, mirror):
    version, stage, _ = selector.DATA[task]
    folder, config = _read_config(ref, version.split("@")[0], stage)
    # 先看分区元数据。遇到测试或模拟运行不打开指标、逐图记录和训练目录。
    _check(
        config["part"] == "val"
        and config["dataset"] == version
        and config.get("simulated", False) is False,
        "只接受指定发布版本的非模拟验证归档",
    )
    info = _metadata(folder, ref, stage)
    _check(
        info["summary"]["part"] == "val"
        and info["inputs"]["model"] == config["model"]
        and "calibration" not in info["inputs"],
        "需要同一模型的验证运行",
    )
    train = _training(task, group, config["model"], info)
    expected = _config(task, group, config, info, train, mirror)
    data = _file(folder, METRICS).read_bytes()
    digest = sha256(data).hexdigest()
    _check(info["summary"]["metrics_sha256"] == digest, "验证指标摘要不符")
    report = json.loads(data)
    _same({k: report[k] for k in expected}, expected, "验证指标身份与阈值来源")
    _check(
        report["simulated"] is False
        and report["geometry"]
        == ("visible_board_mask_union" if task == "board" else logo_obb.GEOMETRY)
        and report["task"] == ("segment" if task == "board" else "obb"),
        "只接受非模拟专项验证几何",
    )
    raw = _file(folder, PREDICTIONS).read_bytes()
    hashes = {"predictions_sha256": sha256(raw).hexdigest()}
    legacy = selector.LEGACY.get(ref)
    if task == "board":
        hashes["masks_fp"] = (legacy or report)["masks_fp"]
        _check(FP.fullmatch(hashes["masks_fp"]), "缺少合法的验证掩膜摘要")
    if legacy:
        _same(hashes, legacy, "历史归档摘要")
    else:
        _same({k: report[k] for k in hashes}, hashes, "逐图记录摘要")
        expected.update(hashes)
    frames = [json.loads(line) for line in raw.splitlines()]
    names = [r["image"] for r in frames]
    _check(len(names) == len(set(names)), "验证帧重复")
    result, extra, truth = (_board if task == "board" else _logo)(frames, report)
    _same(report, {**expected, **result, **extra}, METRICS)
    _same(info["summary"], {**result, "part": "val", "metrics_sha256": digest}, "运行摘要")
    row = {
        "group": "hflip" if mirror else group,
        **train,
        **hashes,
        **_measure(task, result),
        **{
            k: report[k]
            for k in (
                "dataset",
                "dataset_fp",
                "split_fp",
                "geometry",
                "threshold",
                "weights_sha256",
                "device",
                "comparable",
            )
        },
        "ground_truth_fp": fingerprint_of(truth),
        "raw_fp": report.get("raw_fp"),
        "calibration": ref,
        "metrics_sha256": digest,
    }
    scenes = extra["scenes" if task == "board" else "by_game"]
    return football_ablation.Evidence(
        row,
        {name: _measure(task, values) for name, values in scenes.items()},
        list(_failures(task, frames)),
    )


def run(manifest, target, *, require_complete=False):
    """所有检查通过后才创建输出。默认明确列出尚未齐全的种子。"""
    root = get_workspace()
    location = target.resolve()
    _check(
        not target.as_posix().startswith("//")
        and all(
            not location.is_relative_to(root / area.name)
            and not target.absolute().is_relative_to(root / area.name)
            for area in AREAS.values()
        ),
        "请在工作区各运行、数据及配置区域之外选择本机新目录",
    )
    task = _manifest(manifest)

    def read(group, ref, *, mirror):
        try:
            return _archive(task, group, ref, mirror=mirror)
        except (
            PitchsideError,
            OSError,
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            ArithmeticError,
            ImportError,
        ) as exc:
            label = f"{group} 镜像" if mirror else group
            raise ConfigError(f"{label} {ref} 无法核对归档，{exc}") from exc

    report = football_ablation.assemble(task, manifest, read, require_complete=require_complete)
    with new_output(target) as folder:
        return football_ablation.export(report, folder, manifest_fp=fingerprint_of(manifest))


@click.command()
@click.argument("manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--target", required=True, type=click.Path(path_type=Path), help="报告写入本机新目录。"
)
@click.option(
    "--require-complete", is_flag=True, help="缺少预登记组、种子或必要镜像时非零退出且不出表。"
)
def main(manifest, target, require_complete):
    """从 MANIFEST 指定的验证归档重建三种子消融表，不启动训练或推理。"""
    try:
        with diagnostics_to_stderr():
            result = run(read_yaml(manifest), target, require_complete=require_complete)
    except (PitchsideError, OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    state = "组别已齐" if result["complete"] else "有组或种子未齐"
    click.echo(f"{state}，验证消融表已写入 {target}")
    click.echo(f"manifest_sha256={hash_file(target / 'manifest.json')}")


if __name__ == "__main__":
    main()

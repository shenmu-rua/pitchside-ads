"""从明确列出的验证归档重算三种子选择。只读，拒绝测试归档和不完整的对照组。"""

from __future__ import annotations

from pathlib import Path

import click
from verify_football_eval import verify as verify_evaluation
from verify_training import verify as verify_training

from odplatform.common.diagnostics import diagnostics_to_stderr
from odplatform.common.errors import ConfigError, OdpError
from odplatform.common.fileio import read_json, read_yaml
from odplatform.common.fingerprint import canonical_json, fingerprint_of
from odplatform.common.paths import run_dir
from odplatform.common.runs import RUN_REF
from odplatform.eval.football_holdout import BOARD, LOGO
from odplatform.eval.football_selection import (
    ALL_BOARD_GROUPS,
    ALL_LOGO_GROUPS,
    CONTEXT_GROUPS,
    LIGHT_GROUPS,
    PARENT_GROUPS,
    PROTOTYPE_GROUPS,
    SEEDS,
    context_conditions,
    finalize_selection,
    select_board_protocol,
    select_logo_protocol,
    verify_lineage,
    verify_logo_conditions,
)
from odplatform.train.overrides import merge
from odplatform.train.recipe import load_recipe
from odplatform.train.registry import TRAINERS

# 第一份历史归档缺两个字段。外部摘要原样保存在 docs/soccernet-training.md。
LEGACY = {
    "football-board-sn/mask-eval/20261226-142534-f015": {
        "masks_fp": "fp1:sha256:53c36d1f5ed44db080fe0be17d6a5264dc1dcdcaf1317a396bfc6d70f3044a3d",
        "predictions_sha256": "b68902e87726888e647b861eb56131f59111f9e452159e1f01bae65168c57261",
    }
}
DATA = {
    "board": (BOARD, "mask-eval", ALL_BOARD_GROUPS),
    "logo": (LOGO, "obb-eval", ALL_LOGO_GROUPS),
}
INITIAL = {
    "board": "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3",
    "logo": "43fa63102922e0701501241b307420d24fc55e080816888b18bf8c6f96b1a45a",
}


def _require(ok, reason):
    if not ok:
        raise ConfigError(reason)


def _folder(ref, dataset, stage):
    _require(
        isinstance(ref, str) and RUN_REF.fullmatch(ref) and ref.startswith(f"{dataset}/{stage}/"),
        f"需要 {dataset}/{stage} 的完整引用",
    )
    return run_dir(stage, ref.split("/")[-1], dataset)


def _refine_params(group: str) -> dict:
    return {
        "imgsz": 960 if group in ("tune", "phase") else 1536,
        "phase": group not in ("tune", "large", *LIGHT_GROUPS),
        "fragment_gain": 2.0 if group in ("fragments", "joint") else 0.0,
        "background_gain": 4.0 if group in ("background", "joint") else 0.0,
        "degrees": 6.0 if group == "tilt" else 4.0,
    }


def _recipe(group: str, seed: int, ratio: int | None, *, parent=None):
    """复用项目四段配方和同一环境的训练器默认参数，逐字段比较实际配置。"""
    sets = [] if seed == 42 else [f"framework.seed={seed}"]
    if group in ("ratio4", "ratio2", "boundary"):
        name = "football-board-sn-boundary" if group == "boundary" else "football-board-sn"
        expected = ratio if group == "boundary" else int(group[-1])
        _require(expected in (2, 4) and expected == ratio, "实例组的掩膜倍率不一致")
        if ratio == 2:
            sets.append("framework.mask_ratio=2")
    elif group in ("union", "union_edge"):
        name = "football-board-sn-union"
        if group == "union_edge":
            sets.append("framework.edge_gain=1.0")
    elif group in PARENT_GROUPS:
        name = "football-board-sn-refine"
        _require(parent and set(parent) == {"parent", "parent_sha256"}, "缺少父训练或权重摘要")
        sets.extend(f"trainer.params.{k}={v}" for k, v in parent.items())
        if group in LIGHT_GROUPS:
            sets.append("trainer.params.local_exposure=true")
        sets.extend(f"framework.{k}={str(v).lower()}" for k, v in _refine_params(group).items())
    elif group in CONTEXT_GROUPS:
        _require(parent is None, "整图语义训练不接受微调父权重")
        name = "football-board-sn-context"
        params = context_conditions(group)
        sets.append(f"trainer.params.fusion={str(params['fusion']).lower()}")
        sets.extend(
            f"framework.{k}={str(params[k]).lower()}" for k in ("imgsz", "phase", "degrees")
        )
    else:
        _require(group in ALL_LOGO_GROUPS, "未知定位组")
        base = group.removesuffix("_n8").removesuffix("_proto")
        if group in PROTOTYPE_GROUPS:
            sets.append("trainer.params.logo_prototype=true")
        name = {
            "strip": "football-logo-ee-strip",
            "strip_window": "football-logo-ee-strip-window",
        }.get(base, "football-logo-ee")
        if group.endswith("_n8"):
            name += "-n8"
        if base == "rotation":
            sets.append("framework.degrees=20.0")
    recipe = load_recipe(name)
    trainer = TRAINERS.get(recipe.trainer)(**(recipe.trainer_params | (parent or {})))
    config, _ = merge(trainer.defaults(), recipe.to_dict(), sets)
    return config, fingerprint_of(recipe.to_dict())


def _validation_params(task, group):
    if group in CONTEXT_GROUPS:
        return {"device": "0", "imgsz": context_conditions(group)["imgsz"]}
    if group in PARENT_GROUPS:
        return {"device": "0", "imgsz": _refine_params(group)["imgsz"]}
    common = {"device": "0", "imgsz": 960}
    if group in ("union", "union_edge"):
        return common
    return {
        **common,
        "batch": 1,
        "rect": True,
        "iou": 0.7,
        "max_det": 300 if task == "board" else 100,
        "conf": 0.025 if task == "board" else 0.001,
    }


def _read_candidate(task, group, ref, trusted, *, hflip=False):
    dataset = DATA[task][0].split("@")[0]
    folder = _folder(ref, dataset, DATA[task][1])
    info = read_json(folder / "run.json")
    _require(
        info["summary"]["part"] == "val" and info["status"] == "succeeded",
        "选模只接受成功的验证运行",
    )
    evidence = verify_evaluation(ref, **LEGACY.get(ref, {}))
    _require(evidence["archived_hashes"] or ref in LEGACY, "缺少可追溯的逐帧预测摘要")
    model = evidence["model"]
    train_folder = _folder(model, dataset, "train")
    training = verify_training(model, trusted_checkpoint=trusted)
    config = read_yaml(train_folder / "config.yaml")
    train_meta = read_json(train_folder / "run.json")
    framework = training["framework"]
    seed, ratio = framework["seed"], framework.get("mask_ratio")
    parent = None
    if group in PARENT_GROUPS:
        parent = {k: framework[k] for k in ("parent", "parent_sha256")}
    expected, recipe_fp = _recipe(group, seed, ratio, parent=parent)
    _require(
        canonical_json(config) == canonical_json(expected)
        and train_meta["inputs"]["recipe_fp"] == recipe_fp,
        f"{model} 的完整配方与实验约定不符",
    )
    _require(
        training["ok"]
        and evidence["ok"]
        and training["dataset"] == evidence["dataset"] == DATA[task][0]
        and training["dataset_fp"] == evidence["dataset_fp"]
        and training["split_fp"] == evidence["split_fp"]
        and training["weights_sha256"] == evidence["weights_sha256"]
        and training["pretrained_sha256"] == INITIAL[task]
        and training["epochs"] == (32 if group in PARENT_GROUPS else 80)
        and training["mlflow_status"] == "FINISHED"
        and training["images"]["val"] == evidence["images"] == (100 if task == "board" else 13)
        and evidence["part"] == "val"
        and evidence["thresholds_from"] == ref
        and canonical_json(evidence["params"])
        == canonical_json({**_validation_params(task, group), **({"hflip": True} if hflip else {})})
        and evidence["device"] == "cuda:0",
        f"{ref} 数据、训练或评估条件不符",
    )
    versions = training["code"], info["code"]
    _require(
        all(k["dirty"] is False and k["git_commit"] and k["lock"] for k in versions)
        and versions[0]["lock"] == versions[1]["lock"],
        "代码未提交或训练评估依赖锁不一致",
    )
    if task == "board":
        _require(
            read_json(folder / "metrics.json")["thresholds"] == [i / 20 for i in range(1, 20)],
            f"{ref} 验证候选阈值范围不符",
        )
        exposure = (training.get("union") or {}).get("local_exposure")
        _require((exposure is not None) == (group in LIGHT_GROUPS), "局部光照记录与组别不符")
        primary, secondary = evidence["global_iou"], evidence["mean_positive_iou"]
    else:
        _require(
            evidence["instances"] == 33 and evidence["tp"] > 0,
            f"{ref} 标志验证样本数异常或无正确定位，不能冻结",
        )
        prototype = training["logo_prototype"]
        _require(
            (prototype is not None) == (group in PROTOTYPE_GROUPS),
            "标志初始化与实验组不符",
        )
        trace = training["optimizer_trace"]
        strip, window = training["logo_strip"], training["logo_window"]
        _require(
            trace
            and trace["train_images"] == 19
            and (strip is not None) == group.startswith("strip")
            and (window is not None) == ("_window_" in group)
            and (window is None or (window["seed"] == seed and window["train_boxes"] == 69)),
            "标志训练图、拼接或子窗记录与配方不符",
        )
        sampling = {
            **{
                k: trace[k]
                for k in ("steps", "nonzero_lr_steps", "pure_single_steps", "tail_batches")
            },
            "stacked": strip["stacked"] if strip else 0,
            "window_donors": window["seen"] if window else 0,
            "eligible": window["eligible"] if window else 0,
            "windows": window["applied"] if window else 0,
            "excluded_boxes": window["excluded_boxes"] if window else 0,
            "prototype_forwards": prototype["forward_batches"] if prototype else 0,
            "prototype_targets": prototype["covered_boxes"] if prototype else 0,
            "prototype_parameters": prototype["parameters"] if prototype else 0,
        }
        primary, secondary = evidence["AP50-95"], evidence["AP50"]
    return {
        "group": group,
        **({"hflip": True} if hflip else {}),
        "seed": seed,
        "mask_ratio": ratio,
        "imgsz": framework["imgsz"],
        **({"sampling": sampling} if task == "logo" else {}),
        **(
            {
                f"projection_{tag}": [level[f"{tag}_sha256"] for level in prototype["levels"]]
                for tag in ("before", "after")
            }
            if task == "logo" and prototype
            else {}
        ),
        **(parent or {}),
        **({"local_exposure": exposure} if group in LIGHT_GROUPS else {}),
        **(
            {k: framework.get(k) for k in context_conditions(group)}
            if group in CONTEXT_GROUPS
            else {}
        ),
        "primary": primary,
        "secondary": secondary,
        "model": model,
        "calibration": ref,
        "threshold": evidence["threshold"],
        "weights_sha256": training["weights_sha256"],
        "metrics_sha256": evidence["metrics_sha256"],
        "mlflow_run": training["mlflow_run"],
        "training_commit": versions[0]["git_commit"],
        "validation_commit": versions[1]["git_commit"],
        "lock": versions[0]["lock"],
        "dataset_fp": training["dataset_fp"],
        "split_fp": training["split_fp"],
    }


def choose(
    manifest: dict, *, trusted_checkpoints: bool = False, training_only: bool = False
) -> dict:
    """清单只列组名和验证引用，种子、指标、阈值和权重绑定均从原始记录读取。"""
    _require(
        isinstance(manifest, dict)
        and set(manifest) in ({"task", "groups"}, {"task", "groups", "hflip"}),
        "清单字段无效",
    )
    task, groups = manifest["task"], manifest["groups"]
    _require(isinstance(task, str) and task in DATA, "task 须为 board 或 logo")
    version, _, order = DATA[task]
    _require(isinstance(groups, dict) and set(groups) == set(order), "必须提供所有预定实验组")
    entries = []
    for group in order:
        refs = groups[group]
        _require(isinstance(refs, list) and len(refs) == len(SEEDS), f"{group} 必须有三次验证运行")
        entries.extend((group, ref) for ref in refs)
    _require(
        all(isinstance(ref, str) for _, ref in entries)
        and len({ref for _, ref in entries}) == len(entries),
        "验证引用不合法或重复",
    )
    rows = [_read_candidate(task, group, ref, trusted_checkpoints) for group, ref in entries]
    for key in ("model", "mlflow_run"):
        _require(len({r[key] for r in rows}) == len(rows), f"候选重复使用了 {key}")
    for key in ("dataset_fp", "split_fp", "lock"):
        _require(len({r[key] for r in rows}) == 1, f"候选的 {key} 不一致")
    rows.sort(key=lambda r: (order.index(r["group"]), r["seed"]))
    stats = select_board_protocol(rows) if task == "board" else select_logo_protocol(rows)
    if task == "board":
        verify_lineage(rows, stats)
    else:
        verify_logo_conditions(rows)
    if training_only:
        _require("hflip" not in manifest, "训练初选只读取普通清单")
        return {
            "schema": "football-training-shortlist-v1",
            "task": task,
            "dataset": version,
            "checkpoints_read": trusted_checkpoints,
            "statistics": stats,
            "candidates": [r for r in rows if r["group"] == stats["selected_group"]],
        }
    derived = {}
    if "hflip" in manifest:
        refs = manifest["hflip"]
        group = stats["selected_group"]
        _require(
            task == "board"
            and group not in ("ratio4", "ratio2", "boundary")
            and isinstance(refs, list)
            and len(refs) == len(SEEDS)
            and all(isinstance(x, str) for x in refs)
            and len(set(refs)) == len(refs)
            and not set(refs).intersection(ref for _, ref in entries),
            "镜像清单须为稠密赢家的三份独立验证",
        )
        derived["hflip"] = sorted(
            [_read_candidate(task, group, ref, trusted_checkpoints, hflip=True) for ref in refs],
            key=lambda r: r["seed"],
        )
    stats, chosen, digest = finalize_selection(rows, stats, **derived)
    return {
        "schema": "football-validation-choice-v1",
        "task": task,
        "dataset": version,
        "checkpoints_read": trusted_checkpoints,
        "rows": rows,
        "statistics": stats,
        "selected": chosen,
        **derived,
        "fingerprint": digest,
    }


@click.command()
@click.argument("manifest", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--trusted-checkpoints", is_flag=True, help="仅本机自产可信权重可启用。逐个检查权重内部的配置。"
)
@click.option(
    "--training-only", is_flag=True, help="只列训练阶段获选组和三份权重，不能用于授权测试。"
)
def main(manifest, trusted_checkpoints, training_only):
    """核验 MANIFEST 中全部三种子验证结果，输出可复算 JSON，不启动测试推理。"""
    try:
        with diagnostics_to_stderr():
            result = choose(
                read_yaml(manifest),
                trusted_checkpoints=trusted_checkpoints,
                training_only=training_only,
            )
    except (
        OdpError,
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
        ImportError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

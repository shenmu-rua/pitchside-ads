"""按相同配方的三个验证归档核验标志大小、角度分组与漏检原因。"""

from __future__ import annotations

import click
from verify_football_eval import _check, _run, verify

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.eval.logo_errors import compare, diagnose, validation_transfer

DATASET = "football-logo-ee"


def _validated(ref):
    observed = []

    def on_validation(rows, sizes, report):
        observed.append((rows, sizes, report))

    proof = verify(ref, on_logo_val=on_validation)
    ((rows, sizes, report),) = observed
    return proof, rows, sizes, report


def run(refs):
    _check(len(refs) == len(SEEDS) and len(set(refs)) == len(SEEDS), "需要三次不同的验证运行")
    results = {}
    identity = common = None
    for ref in refs:
        proof, rows, sizes, m = _validated(ref)
        train, info = _run(m["model"], ("train",))
        config = read_yaml(train / "config.yaml")
        seed = config["framework"].pop("seed")
        _check(type(seed) is int and seed in SEEDS and seed not in results, "种子无效或重复")
        _check(
            proof["ok"]
            and proof["part"] == "val"
            and proof["ref"] == m["thresholds_from"] == ref
            and info["dataset"] == DATASET
            and config["dataset"] == m["dataset"]
            and config["framework"]["imgsz"] == m["imgsz"] == m["params"]["imgsz"]
            and all(m[k] == info["inputs"].get(k) for k in ("dataset_fp", "recipe_fp")),
            "训练来源不符",
        )
        common = {
            k: m[k]
            for k in (
                "dataset_fp",
                "split_fp",
                "recipe_fp",
                "comparable",
                "device",
                "imgsz",
                "params",
            )
        }
        signature = fingerprint_of([common, config])
        if identity is None:
            identity = signature
        _check(signature == identity, "训练设置或评估口径不一致")
        errors = diagnose(rows, sizes, m["threshold"], m["imgsz"])
        results[seed] = dict(
            ref=ref,
            model=m["model"],
            weights_sha256=m["weights_sha256"],
            predictions_sha256=m["predictions_sha256"],
            transfer=validation_transfer(rows, m["threshold"]),
            **errors,
        )
    return {
        "schema": "logo-errors-v1",
        "part": "val",
        "signature": identity,
        "protocol": common,
        **compare(results),
    }


@click.command()
@click.argument("refs", nargs=3)
def main(refs):
    """给出三个完整的标志验证引用。仅读取归档，不加载模型。"""
    try:
        with diagnostics_to_stderr():
            result = run(refs)
    except (
        PitchsideError,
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

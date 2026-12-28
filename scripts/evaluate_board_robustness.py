"""只针对栏面验证归档的抗干扰诊断。未明确选择 quick 或 full 时只展示方案。"""

from __future__ import annotations

import click
from verify_football_eval import verify

from pitchside_ads.common.errors import ExitCode, PitchsideError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.eval import board_robustness as robustness
from pitchside_ads.eval.gate import GateError


def evaluate(ref: str, mode: str) -> dict:
    return robustness.run_study(ref, mode, verify=verify)


@click.command()
@click.argument("ref", required=False)
@click.option("--quick", is_flag=True, help="固定 CPU，最多 4 帧，每种扰动各 1 档。")
@click.option("--full", is_flag=True, help="全部验证帧和分级扰动，沿用验证设备。")
def main(ref, quick, full):
    """只接受完整的栏面验证运行 REF。省略全部参数仅打印固定方案。"""
    if quick and full:
        raise click.UsageError("--quick 与 --full 不能同时使用")
    if not (quick or full):
        if ref is not None:
            raise click.UsageError("执行须明确选择 --quick 或 --full")
        click.echo(
            canonical_json(
                {"plan_only": True, **{k: robustness.protocol(k) for k in ("quick", "full")}}
            )
        )
        return
    if ref is None:
        raise click.UsageError("须提供完整的 mask-eval 验证运行引用")
    try:
        result = evaluate(ref, "quick" if quick else "full")
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ImportError,
        RuntimeError,
    ) as exc:
        message = "，".join(exc.problems) if isinstance(exc, GateError) else str(exc)
        click.echo(canonical_json({"ok": False, "ref": ref, "error": message}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

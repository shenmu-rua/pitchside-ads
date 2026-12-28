"""只读复用专项归档核验器，输出原图误差分解 JSON。"""

import click
from verify_football_eval import verify

from pitchside_ads.common.errors import ExitCode, PitchsideError
from pitchside_ads.common.fingerprint import canonical_json
from pitchside_ads.eval.board_errors import BoardErrors
from pitchside_ads.eval.gate import GateError


def analyze(ref: str, *, part="val", masks_fp=None, predictions_sha256=None) -> dict:
    study = BoardErrors()
    archive = verify(
        ref,
        mask_part=part,
        on_mask=study.add,
        masks_fp=masks_fp,
        predictions_sha256=predictions_sha256,
    )
    # 旧归档可验算逐帧指标。没有原始摘要时明确标记，不能把当前指纹当作历史证明。
    sources = {}
    for key, external in (("masks_fp", masks_fp), ("predictions_sha256", predictions_sha256)):
        sources[key] = (
            "archived"
            if archive["archived_hashes"]
            else ("external" if external is not None else "computed_only")
        )
    return {"ok": True, "hash_sources": sources, **study.report(archive)}


@click.command()
@click.argument("ref")
@click.option(
    "--part",
    type=click.Choice(["val", "test"]),
    default="val",
    show_default=True,
    help="测试分析需显式指定 test，并提供已归档的测试运行引用。",
)
@click.option("--masks-fp", help="旧版分割归档另存的预测掩膜目录指纹。")
@click.option("--predictions-sha256", help="旧版分割归档另存的逐帧记录摘要。")
def main(ref, part, masks_fp, predictions_sha256):
    """复核完整 mask-eval 引用 REF，输出汇总、分场景和逐帧误差。只读，不推理。"""
    try:
        result = analyze(ref, part=part, masks_fp=masks_fp, predictions_sha256=predictions_sha256)
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ImportError,
    ) as exc:
        message = "，".join(exc.problems) if isinstance(exc, GateError) else str(exc)
        click.echo(canonical_json({"ok": False, "ref": ref, "error": message}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

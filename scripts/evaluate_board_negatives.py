"""冻结后单独检查逐帧复核的无栏全帧。"""

import json

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.logs import setup_logging
from pitchside_ads.eval.board_negatives import evaluate_board_negatives
from pitchside_ads.eval.gate import GateError


@click.command()
@click.argument("model")
@click.option("--calibration", required=True, help="同模型的 mask-eval 验证运行引用。")
def main(model: str, calibration: str) -> None:
    """对 MODEL 使用冻结参数，报告补充无栏样本的逐场、逐帧误报计数。"""
    setup_logging()
    try:
        with diagnostics_to_stderr():
            report = evaluate_board_negatives(model, calibration=calibration)
    except GateError as exc:
        raise click.ClickException("\n".join(exc.problems)) from exc
    except PitchsideError as exc:
        raise click.ClickException(exc.message) from exc
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

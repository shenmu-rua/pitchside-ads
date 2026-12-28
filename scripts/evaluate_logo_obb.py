"""对已归档的 logo 旋转框模型进行四边形专项评估。"""

import json

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.logs import setup_logging
from pitchside_ads.eval.gate import GateError
from pitchside_ads.eval.logo_obb import evaluate_logo_obb


@click.command()
@click.argument("model")
@click.option("--part", type=click.Choice(["val", "test"]), default="val", show_default=True)
@click.option("--calibration", help="测试必填。指定同模型的 obb-eval 验证运行引用。")
@click.option("--device", default="", help="例如 cpu 或 0，测试默认沿用验证设备。")
def main(model, part, calibration, device):
    """按原始四角点评估 MODEL，验证集选择 F1 阈值，测试集只报告。"""
    setup_logging()
    try:
        with diagnostics_to_stderr():
            report = evaluate_logo_obb(model, part=part, device=device, calibration=calibration)
    except GateError as exc:
        raise click.ClickException("\n".join(exc.problems)) from exc
    except PitchsideError as exc:
        raise click.ClickException(exc.message) from exc
    fields = (
        "ref",
        "part",
        "images",
        "instances",
        "AP50",
        "AP50-95",
        "threshold",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "F1",
        "thresholds_from",
    )
    click.echo(json.dumps({k: report[k] for k in fields}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

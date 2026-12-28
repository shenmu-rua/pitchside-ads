"""核验足球广告栏的原图并集。验证记录即冻结方案，测试时必须给出 --calibration。"""

import json

import click

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.logs import setup_logging
from pitchside_ads.eval.board_masks import evaluate_board_masks
from pitchside_ads.eval.gate import GateError


@click.command()
@click.argument("model")
@click.option("--part", type=click.Choice(["val", "test"]), default="val", show_default=True)
@click.option("--device", default="", help="推理设备，例如 cpu 或 0。测试时默认沿用验证设置。")
@click.option(
    "--threshold",
    type=float,
    multiple=True,
    help="仅验证可重复指定。默认 0.05 到 0.95，步长 0.05。",
)
@click.option("--nms-iou", type=float, help="仅验证可设。默认沿用平台的 NMS IoU。")
@click.option("--max-det", type=int, help="仅验证可设。默认沿用平台每帧实例数上限。")
@click.option("--calibration", help="测试必填，使用已有的 mask-eval 验证运行引用。")
@click.option(
    "--hflip",
    is_flag=True,
    default=None,
    help="仅稠密验证。原图与镜像各预测一次，逆变换后平均概率。",
)
def main(model, part, device, threshold, nms_iou, max_det, calibration, hflip):
    """逐帧评估 MODEL 的可见广告栏分割。在验证集上选阈值，测试集上只报告。"""
    setup_logging()
    grid = threshold or (tuple(i / 20 for i in range(1, 20)) if part == "val" else None)
    try:
        with diagnostics_to_stderr():
            report = evaluate_board_masks(
                model,
                part=part,
                device=device,
                thresholds=grid,
                nms_iou=nms_iou,
                max_det=max_det,
                calibration=calibration,
                hflip=hflip,
            )
    except GateError as exc:
        raise click.ClickException("\n".join(exc.problems)) from exc
    except PitchsideError as exc:
        raise click.ClickException(exc.message) from exc
    fields = (
        "ref",
        "part",
        "images",
        "global_iou",
        "mean_positive_iou",
        "empty_images",
        "empty_fp_rate",
        "threshold",
        "thresholds_from",
    )
    click.echo(json.dumps({k: report[k] for k in fields}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

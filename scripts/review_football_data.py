"""开发比赛的数据复核，结果独立保存在平台运行目录中。"""

from __future__ import annotations

import click

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.naming import check_name
from pitchside_ads.common.paths import get_workspace, raw_source_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.eval.football_holdout import BOARD, LOGO
from pitchside_ads.football.registry import STAGES


@click.group()
def main() -> None:
    """复核已授权的独立开发数据。"""


def _source(name: str, fmt: str):
    check_name(name, "数据集")
    if name in (BOARD.partition("@")[0], LOGO.partition("@")[0]):
        raise ConfigError("不能将预注册保留集用于标注复核")
    directory = raw_source_dir(name)
    if (
        directory.resolve() != get_workspace().resolve() / "data" / "raw" / name
        or not directory.is_dir()
    ):
        raise ConfigError("需要工作区内的开发数据目录")
    return READERS.get(fmt)(directory, missing_label="unlabeled")


@main.command()
@click.argument("left")
@click.argument("right")
@click.option("--left-format", default="label_studio")
@click.option("--right-format", default="label_studio")
@click.option("--quad", is_flag=True)
@click.option("--min-iou", type=float, default=0.5)
@click.option("--max-examples", type=int, default=30)
def agree(
    left: str,
    right: str,
    left_format: str,
    right_format: str,
    quad: bool,
    min_iou: float,
    max_examples: int,
) -> None:
    """对照 data/raw 下两份包含相同图片的标注目录。"""
    try:
        if left == right:
            raise ConfigError("请分别指定两份独立的标注")
        stage = "quad-agreement" if quad else "annotation-agreement"
        params = STAGES.check_params(
            stage, {"min_iou": min_iou, "max_examples": max_examples}, where=stage
        )
        config = {
            "left": left,
            "right": right,
            "left_format": left_format,
            "right_format": right_format,
            **params,
        }
        with start_run(stage, dataset=left, config=config) as run:
            a, b = _source(left, left_format), _source(right, right_format)
            review = STAGES.get(stage)(**params)(a, b)
            for key, src in (("left", a), ("right", b)):
                run.add_input(key, review["sources"][key])
                if hasattr(src, "save_decisions"):
                    src.save_decisions(run.path(f"{key}-decisions.json"))
            write_json(run.path("agreement.json"), review)
            run.summary.update(
                compared=review["compared"],
                agreement=review["objects"]["agreement"],
                worst_class=review["worst_class"],
            )
        click.echo(f"已核对 {review['compared']} 张图片，结果见 {run.ref}")
    except PitchsideError as exc:
        raise click.ClickException(exc.message) from None


@main.command()
@click.argument("dataset")
@click.argument("run_ids", nargs=-1, required=True)
def results(dataset: str, run_ids: tuple[str, ...]) -> None:
    """传入已完成的普通 eval 运行编号，按已绑定的数据版本复核。"""
    try:
        with start_run("group-review", dataset=dataset, config={"eval": list(run_ids)}) as run:
            review = STAGES.get("group-review")()(dataset, list(run_ids))
            for key in run_ids:
                run.add_input(key, f"{dataset}/eval/{key}")
            write_json(run.path("results.json"), review)
            run.summary.update(protocol=review["protocol"], method=review["method"])
        click.echo(f"重算完成，结果见 {run.ref}")
    except PitchsideError as exc:
        raise click.ClickException(exc.message) from None


if __name__ == "__main__":
    main()

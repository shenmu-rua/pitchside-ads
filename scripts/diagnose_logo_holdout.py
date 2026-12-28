"""只读复核已计次的正式标志测试，按场汇总误差。"""

import click
from verify_football_eval import _verify

from pitchside_ads.common.diagnostics import diagnostics_to_stderr
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fingerprint import canonical_json


@click.command()
@click.argument("ref")
def main(ref):
    """提供已冻结的 football-logo-ee/obb-eval/运行编号，只输出汇总。"""
    try:
        with diagnostics_to_stderr():
            result = _verify(ref, logo_holdout=True)
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ImportError,
        AttributeError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()

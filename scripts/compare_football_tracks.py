"""只在本机核验足球报告并比较四种跟踪配置。"""

import argparse
import sys
from pathlib import Path

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.football.track_replay import replay_tracks


def main(args=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="已解压的本机核验目录")
    parser.add_argument("--manifest-sha256", required=True, help="独立保存的原清单 SHA-256")
    parser.add_argument("--authorization-ref", required=True, help="画面授权记录编号")
    parser.add_argument("--truth", type=Path, help="完整的人工轨迹标注 JSON，省略时不计算准确性")
    parser.add_argument("--min-iou", type=float, default=0.25, help="帧间关联门槛，默认 0.25")
    parser.add_argument("--eval-iou", type=float, default=0.5, help="人工真值配对门槛，默认 0.5")
    parser.add_argument(
        "--target", type=Path, required=True, help="新结果目录，复核时指向原结果目录"
    )
    parser.add_argument("--verify-sha256", help="只读重放并核对原 tracks.json 的 SHA-256")
    options = parser.parse_args(args)
    try:
        pin = replay_tracks(**vars(options))
    except PitchsideError as exc:
        sys.stderr.write(exc.message + "\n")
        if exc.hint:
            sys.stderr.write(exc.hint + "\n")
        return int(exc.exit_code)
    if options.truth is None:
        sys.stdout.write("无人工轨迹真值，仅输出关联诊断。\n")
    sys.stdout.write(f"tracks.json  {pin}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""本地合成高分辨率微调冒烟的数据源，真实 CUDA 检查单独运行。"""

from pathlib import Path
from runpy import run_path

import pytest


def test_refinement_smoke_has_separate_disjoint_synthetic_inputs():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from odplatform.train.board_refinement import fragment_mask

    script = run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/smoke_board_refinement.py")
    )
    make = script["_synthetic"]
    x, y = make(42, (864, 1536), 1)[0]
    other, _ = make(43, (864, 1536), 1)[0]
    assert not np.array_equal(x, other)
    assert np.array_equal(x, make(42, (864, 1536), 1)[0][0])
    assert x.shape == (864, 1536, 3) and x.dtype == y.dtype == np.uint8
    assert fragment_mask(y, 1536)[1] == 1
    assert np.array_equal(y == 1, x[:, :, 0] >= 150)

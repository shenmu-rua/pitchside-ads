"""本地合成高分辨率微调冒烟的数据源，真实 CUDA 检查单独运行。"""

from pathlib import Path
from runpy import run_path

import pytest


@pytest.mark.parametrize("shape,gain", [((864, 1536), 4.0), ((1088, 1920), 0.0)])
def test_refinement_smoke_has_separate_disjoint_synthetic_inputs(shape, gain):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from pitchside_ads.train.board_refinement import fragment_mask

    script = run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/smoke_board_refinement.py")
    )
    assert script["_settings"](shape[1]) == (shape, gain)
    make = script["_synthetic"]
    x, y = make(42, shape, 1)[0]
    other, _ = make(43, shape, 1)[0]
    assert not np.array_equal(x, other)
    assert np.array_equal(x, make(42, shape, 1)[0][0])
    assert x.shape == (*shape, 3) and x.dtype == y.dtype == np.uint8
    assert fragment_mask(y, shape[1])[1] == 1
    assert np.array_equal(y == 1, x[:, :, 0] >= 150)


@pytest.mark.parametrize("value", [True, 1920.0, 960, 1088, 2048])
def test_refinement_smoke_wont_silently_change_training_size(value):
    from pitchside_ads.common.errors import ConfigError

    script = run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/smoke_board_refinement.py")
    )
    with pytest.raises(ConfigError, match="长边"):
        script["_settings"](value)

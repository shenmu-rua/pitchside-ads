"""三种子选模专项测试。分数全部人工构造，独立固定预先约定的组名与种子。"""

import json
import math
from copy import deepcopy

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.football_selection import select_board, select_logo

SEEDS = (42, 137, 2026)
BOARD = ("ratio4", "ratio2", "boundary", "union", "union_edge")
LOGO = ("default", "rotation", "strip")
BOTH = [(select_board, BOARD), (select_logo, LOGO)]


def rows_for(groups, *, primary=None, secondary=None):
    return [
        {
            "group": group,
            "seed": seed,
            "primary": (primary or {}).get(group, (0.56,) * 3)[i],
            "secondary": (secondary or {}).get(group, (0.81,) * 3)[i],
            "ref": f"synthetic/{group}/{seed}",
        }
        for group in groups
        for i, seed in enumerate(SEEDS)
    ]


@pytest.mark.parametrize(("select", "groups"), BOTH)
def test_complete_tie_is_order_independent_and_json_safe(select, groups):
    rows = rows_for(groups)
    original = deepcopy(rows)
    result = select(rows)
    assert rows == original
    assert result == select(rows[::-1]) == json.loads(json.dumps(result, allow_nan=False))
    assert result["baseline_group"] == result["selected_group"] == groups[0]
    assert result["selected_seed"] == 42
    assert result["seeds"] == list(SEEDS)
    assert result["rule"]["group_order"] == list(groups)
    assert result["rule"]["min_primary_gain"] == 0.005
    assert result["rule"]["min_improved_seeds"] == 2
    assert list(result["groups"]) == list(groups)
    assert result["groups"][groups[0]]["checks"] is None
    assert [g for g, stats in result["groups"].items() if stats["eligible"]] == [groups[0]]


def test_board_selects_ratio_before_replacements_without_applying_their_gate():
    rows = rows_for(
        BOARD,
        primary={"ratio2": (0.56, 0.56, 0.563), "boundary": (0.565,) * 3},
        secondary={"ratio2": (0.75,) * 3},
    )
    result = select_board(rows)
    assert (result["primary_metric"], result["secondary_metric"]) == (
        "global_iou",
        "mean_positive_iou",
    )
    assert result["baseline_group"] == result["selected_group"] == "ratio2"
    assert result["selected_seed"] == 2026
    assert not result["groups"]["ratio4"]["eligible"]
    assert result["groups"]["ratio2"]["checks"] is None
    assert result["groups"]["boundary"]["primary_mean_delta"] == 0.004
    assert result["groups"]["boundary"]["checks"]["primary_gain"] is False


def test_exact_ratio_tie_with_different_values_keeps_ratio4():
    result = select_board(
        rows_for(
            BOARD,
            primary={
                "ratio4": (0.1, 0.2, 0.3),
                "ratio2": (0.15, 0.3, 0.15),
                **{group: (0.20,) * 3 for group in BOARD[2:]},
            },
        )
    )
    assert result["baseline_group"] == result["selected_group"] == "ratio4"
    assert result["selected_seed"] == 2026


@pytest.mark.parametrize(("select", "groups"), BOTH)
@pytest.mark.parametrize(
    ("scores", "secondary", "checks"),
    [
        ((0.565,) * 3, (0.81,) * 3, (True, True, True)),
        ((0.565, 0.57, 0.56), (0.8, 0.82, 0.81), (True, True, True)),
        ((0.569, 0.569, 0.557), (0.81,) * 3, (True, True, True)),
        ((math.nextafter(0.565, 0.0),) * 3, (0.81,) * 3, (False, True, True)),
        ((0.59, 0.56, 0.56), (0.81,) * 3, (True, False, True)),
        ((0.59, 0.55, 0.55), (0.82,) * 3, (False, False, True)),
        ((0.57,) * 3, (0.81, 0.82, 0.79), (True, True, False)),
        ((0.57,) * 3, (0.81, 0.81, math.nextafter(0.81, 0.0)), (True, True, False)),
    ],
)
def test_replacement_is_inclusive_with_strictly_positive_paired_wins(
    select, groups, scores, secondary, checks
):
    # 直接用二进制浮点数相减会将首个临界示例误判为不达标。
    assert 0.565 - 0.56 < 0.005
    trial = groups[-1]
    result = select(rows_for(groups, primary={trial: scores}, secondary={trial: secondary}))
    stats = result["groups"][trial]
    assert stats["checks"] == dict(
        zip(("primary_gain", "paired_wins", "secondary_non_decreasing"), checks, strict=True)
    )
    assert stats["eligible"] is all(checks)
    assert stats["improved_seeds"] == sum(p > 0.56 for p in scores)
    assert result["selected_group"] == (trial if all(checks) else groups[0])


@pytest.mark.parametrize(("select", "groups"), BOTH)
def test_stdev_and_seed_differences_retain_pairing(select, groups):
    trial = groups[-1]
    primary = {groups[0]: (0.54, 0.61, 0.56), trial: (0.57, 0.60, 0.63)}
    secondary = {trial: (0.83, 0.81, 0.79)}
    rows = rows_for(groups, primary=primary, secondary=secondary)
    result = select(rows[::2] + rows[1::2])
    assert result["selected_group"] == trial and result["selected_seed"] == 2026
    stats = result["groups"][trial]
    assert stats["primary_mean"] == 0.60 and stats["secondary_mean"] == 0.81
    assert stats["primary_stdev"] == pytest.approx(0.03)
    assert stats["secondary_stdev"] == pytest.approx(0.02)
    assert stats["primary_mean_delta"] == 0.03 and stats["secondary_mean_delta"] == 0.0
    assert stats["improved_seeds"] == 2
    assert [p["seed"] for p in stats["by_seed"]] == list(SEEDS)
    assert [p["primary_delta"] for p in stats["by_seed"]] == [0.03, -0.01, 0.07]
    assert [p["secondary_delta"] for p in stats["by_seed"]] == [0.02, 0.0, -0.02]


@pytest.mark.parametrize(("select", "groups"), BOTH)
def test_rank_eligible_means_then_group_order_then_best_seed(select, groups):
    first, last = groups[-2:]
    p = {first: (0.57, 0.60, 0.60), last: (0.61, 0.59, 0.57)}
    result = select(rows_for(groups, primary=p)[::-1])
    assert result["selected_group"] == first
    assert result["selected_seed"] == 137
    p[last] = (0.62, 0.59, 0.57)
    assert select(rows_for(groups, primary=p))["selected_group"] == last
    result = select(rows_for(groups, primary=p, secondary={last: (0.78,) * 3}))
    assert result["selected_group"] == first


def test_documented_board_group_order_and_logo_metrics():
    result = select_board(rows_for(BOARD, primary={g: (0.58,) * 3 for g in BOARD[2:]}))
    assert result["selected_group"] == "boundary"
    result = select_logo(rows_for(LOGO, secondary={"rotation": (0.99,) * 3}))
    assert (result["primary_metric"], result["secondary_metric"]) == ("AP50-95", "AP50")
    assert result["selected_group"] == "default"


@pytest.mark.parametrize(("select", "groups"), BOTH)
def test_partial_duplicates_bad_container_and_unplanned_rows_fail(select, groups):
    rows = rows_for(groups)
    with pytest.raises(ConfigError, match="缺少"):
        select([])
    with pytest.raises(ConfigError, match=f"{groups[-1]}/2026"):
        select(rows[:-1])
    with pytest.raises(ConfigError, match="重复"):
        select([*rows[:-1], rows[0]])
    with pytest.raises(ConfigError, match="组别"):
        select([*rows, {**rows[0], "group": "extra"}])
    with pytest.raises(ConfigError, match="种子"):
        select([*rows, {**rows[0], "seed": 999}])
    with pytest.raises(ConfigError, match="字典"):
        select([None, *rows])
    with pytest.raises(ConfigError, match="列表"):
        select(None)


@pytest.mark.parametrize(("select", "groups"), BOTH)
@pytest.mark.parametrize("field", ["primary", "secondary"])
@pytest.mark.parametrize(
    "bad", [True, False, None, "0.56", [], math.nan, math.inf, -math.inf, -0.1, 1.01]
)
def test_bad_metric_is_never_discarded(select, groups, field, bad):
    rows = rows_for(groups)
    rows[-1][field] = bad
    with pytest.raises(ConfigError, match=field):
        select(rows)


@pytest.mark.parametrize("field", ["group", "seed", "primary", "secondary"])
def test_missing_column_fails(field):
    rows = rows_for(LOGO)
    del rows[0][field]
    with pytest.raises(ConfigError):
        select_logo(rows)


@pytest.mark.parametrize(
    ("field", "bad"),
    [("group", []), ("group", "ratio4"), ("seed", "42"), ("seed", 42.0), ("seed", True)],
)
def test_group_and_seed_have_strict_types(field, bad):
    rows = rows_for(LOGO)
    rows[0][field] = bad
    with pytest.raises(ConfigError):
        select_logo(rows)


EXTRA_BOARD = ("tune", "phase", "large", "detail", "fragments", "background", "joint", "tilt")
EXTRA_LOGO = ("default_n8", "rotation_n8", "strip_n8")


@pytest.mark.parametrize("task", ["board", "logo"])
def test_final_choice_recomputes_original_and_checks_best_seed(task):
    from pitchside_ads.eval.football_selection import select_final_board, select_final_logo

    if task == "board":
        old, new, select = BOARD, EXTRA_BOARD, select_final_board
    else:
        old, new, select = LOGO, EXTRA_LOGO, select_final_logo
    baseline = old[-1]
    rows = rows_for(
        old + new,
        primary={
            baseline: (0.60, 0.60, 0.66),
            new[0]: (0.63, 0.64, 0.65),  # 平均值好于可选组，但最高分没有保住
            new[1]: (0.61, 0.605, 0.66),
            new[2]: (0.61, 0.605, 0.66),
        },
    )
    result = select(rows)
    assert select(rows[::-1]) == result
    assert result["original"]["selected_group"] == baseline
    assert result["comparison"]["baseline_group"] == baseline
    assert result["comparison"]["groups"][new[0]]["checks"] == {
        "primary_gain": True,
        "paired_wins": True,
        "secondary_non_decreasing": True,
        "best_non_decreasing": False,
    }
    assert result["selected_group"] == new[1] and result["selected_seed"] == 2026
    assert result["comparison"]["groups"][new[1]]["primary_mean_delta"] == 0.005
    for invalid in (rows[:-1], rows[3:], [*rows, rows[-1]], rows_for(old)):
        with pytest.raises(ConfigError):
            select(invalid)


def test_refinement_must_be_paired_with_actual_single_channel_parent():
    from pitchside_ads.eval.football_selection import select_final_board, verify_lineage

    rows = rows_for(BOARD + EXTRA_BOARD, primary={"union": (0.8, 0.7, 0.71)})
    result = select_final_board(rows)
    assert result["selected_group"] == "union" and result["selected_seed"] == 42
    for row in rows:
        if row["group"] == "boundary":
            row["mask_ratio"] = 4
        elif row["group"] == "union":
            row.update(model=row["ref"], weights_sha256=str(row["seed"]))
        elif row["group"] in EXTRA_BOARD:
            row.update(parent="synthetic/union/" + str(row["seed"]), parent_sha256=str(row["seed"]))
    verify_lineage(rows, result)
    for key in ("parent", "parent_sha256"):
        changed = deepcopy(rows)
        changed[-1][key] = changed[-2][key]
        with pytest.raises(ConfigError, match="父模型"):
            verify_lineage(changed, result)


CONTEXT = ("native", "native_tilt", "fusion", "fusion_native", "fusion_tilt")


def test_context_keeps_both_choices_and_compares_with_second_winner_only():
    from pitchside_ads.eval.football_selection import select_board_protocol, select_final_board

    rows = rows_for(
        BOARD + EXTRA_BOARD + CONTEXT + ("light", "fullhd"),
        primary={
            "union": (0.6, 0.62, 0.64),
            "phase": (0.625, 0.64, 0.67),
            "native": (0.65, 0.66, 0.66),
            "native_tilt": (0.629, 0.645, 0.67),
            "fusion": (0.635, 0.645, 0.67),
            "fusion_native": (0.635, 0.645, 0.67),
            "fusion_tilt": (0.73,) * 3,
        },
        secondary={"fusion_tilt": (0.81, 0.81, 0.809)},
    )
    before = select_final_board(rows[:39])
    result = select_board_protocol(rows)
    assert len(rows) == 60 and result == select_board_protocol(rows[::-1])
    assert result["original"] == before["original"]
    assert result["comparison"] == before["comparison"]
    assert result["original"]["selected_group"] == "union"
    assert result["context"]["baseline_group"] == before["selected_group"] == "phase"
    groups = result["context"]["groups"]
    assert not groups["native"]["checks"]["best_non_decreasing"]
    assert not groups["native_tilt"]["checks"]["primary_gain"]
    assert not groups["fusion_tilt"]["checks"]["secondary_non_decreasing"]
    assert groups["fusion"]["primary_mean_delta"] == 0.005
    assert groups["fusion"]["eligible"] and groups["fusion_native"]["eligible"]
    assert result["selected_group"] == "fusion" and result["selected_seed"] == 2026
    for bad in (rows[:39], rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ConfigError):
            select_board_protocol(bad)
    same = rows_for(BOARD + EXTRA_BOARD + CONTEXT + ("light", "fullhd"))
    assert select_board_protocol(same)["selected_group"] == "ratio4"


def test_extra_logo_selection_compares_with_second_winner_and_requires_all_seeds():
    from pitchside_ads.eval.football_selection import (
        LOGO_ADDITIONS,
        select_final_logo,
        select_logo_protocol,
    )

    assert LOGO_ADDITIONS[0] == "strip_window_n8"
    rows = rows_for(
        LOGO + EXTRA_LOGO + LOGO_ADDITIONS,
        primary={
            "strip": (0.6, 0.61, 0.64),
            "rotation_n8": (0.62, 0.63, 0.67),
            "strip_window_n8": (0.63, 0.635, 0.67),
        },
    )
    result = select_logo_protocol(rows[::-1])
    previous = select_final_logo(rows[:18])
    assert previous["original"] == result["original"]
    assert previous["comparison"] == result["comparison"]
    assert result["additional"]["baseline_group"] == previous["selected_group"] == "rotation_n8"
    assert result["selected_group"] == "strip_window_n8" and result["selected_seed"] == 2026
    assert result["additional"]["groups"]["strip_window_n8"]["primary_mean_delta"] == 0.005
    for bad in (rows[:18], rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ConfigError):
            select_logo_protocol(bad)
    rows[18]["secondary"] = 0.8
    assert select_logo_protocol(rows)["selected_group"] == "rotation_n8"


def test_logo_protocol_requires_all_frozen_prototype_pairs_without_reranking_stages():
    from pitchside_ads.eval.football_selection import select_logo_protocol

    additions = (
        "strip_window_n8",
        "strip_proto_n8",
        "strip_window_proto_n8",
        "rotation_proto_n8",
        "default_proto_n8",
    )
    rows = rows_for(
        LOGO + EXTRA_LOGO + additions,
        primary={
            "default_n8": (0.57,) * 3,
            **dict.fromkeys(additions, (0.575, 0.57, 0.58)),
        },
    )
    result = select_logo_protocol(rows[::-1])
    assert result["selected_group"] == "strip_window_n8" and result["selected_seed"] == 2026
    assert result["additional"]["rule"]["group_order"] == ["default_n8", *additions]
    for row in rows:
        if row["group"] == "strip_window_n8":
            row["primary"] = 0.56
    assert select_logo_protocol(rows)["selected_group"] == "strip_proto_n8"


@pytest.mark.parametrize(
    ("primary", "secondary", "eligible"),
    [
        ((0.625, 0.645, 0.665), (0.81,) * 3, True),
        ((0.625, 0.645, 0.6649), (0.81,) * 3, False),
        ((0.625, 0.645, 0.665), (0.80, 0.81, 0.81), False),
        ((0.62, 0.64, 0.68), (0.81,) * 3, False),
        ((0.65, 0.65, 0.65), (0.81,) * 3, False),
    ],
)
def test_light_only_challenges_context_winner(primary, secondary, eligible):
    from pitchside_ads.eval.football_selection import select_board_protocol

    rows = rows_for(
        BOARD + EXTRA_BOARD + CONTEXT + ("light", "fullhd"),
        primary={"large": (0.61,) * 3, "fusion": (0.62, 0.64, 0.66), "light": primary},
        secondary={"light": secondary},
    )
    choice = select_board_protocol(rows)
    assert choice["context"]["baseline_group"] == "large"
    assert choice["lighting"]["baseline_group"] == "fusion"
    assert choice["lighting"]["groups"]["light"]["eligible"] is eligible
    assert choice["selected_group"] == ("light" if eligible else "fusion")
    with pytest.raises(ConfigError):
        select_board_protocol(rows[:54])


def test_light_source_and_geometry_cannot_leak_across_groups():
    from pitchside_ads.eval.football_selection import light_conditions, verify_lineage

    seed = 42
    source = "1" * 64
    conditions = light_conditions(seed, source)
    assert (conditions["shadow"], conditions["glare"], conditions["skipped"]) == (522, 526, 2152)
    stats = {"original": {"baseline_group": "ratio2"}}
    parent = dict(group="union", seed=seed, model="x", weights_sha256="y")
    row = dict(group="light", seed=seed, parent="x", parent_sha256="y", imgsz=1536)
    with pytest.raises(ConfigError, match="局部光照"):
        verify_lineage([parent, row], stats)
    row.update(local_exposure=conditions)
    verify_lineage([parent, row], stats)
    for key, value in (("group", "large"), ("imgsz", 960), ("parent", "z"), ("parent_sha256", "z")):
        with pytest.raises(ConfigError):
            verify_lineage([parent, {**row, key: value}], stats)
    for key, value in (("source_sha256", "z" * 64), ("extra", 0), ("protocol", None)):
        with pytest.raises(ConfigError, match="局部光照"):
            verify_lineage([parent, {**row, "local_exposure": {**conditions, key: value}}], stats)


@pytest.mark.parametrize(
    ("primary", "secondary", "eligible"),
    [
        ((0.625, 0.645, 0.665), (0.81,) * 3, True),
        ((0.625, 0.645, 0.6649), (0.81,) * 3, False),
        ((0.625, 0.645, 0.665), (0.80, 0.81, 0.81), False),
        ((0.62, 0.64, 0.68), (0.81,) * 3, False),
        ((0.65, 0.65, 0.65), (0.81,) * 3, False),
    ],
)
def test_fullhd_is_a_separate_last_stage(primary, secondary, eligible):
    from pitchside_ads.eval.football_selection import select_board_protocol

    rows = rows_for(
        BOARD + EXTRA_BOARD + CONTEXT + ("light", "fullhd"),
        primary={
            "fragments": (0.61,) * 3,
            "fusion": (0.62,) * 3,
            "light": (0.62, 0.64, 0.66),
            "fullhd": primary,
        },
        secondary={"fullhd": secondary},
    )
    choice = select_board_protocol(rows)
    assert choice["lighting"]["selected_group"] == "light"
    assert choice["fullhd"]["baseline_group"] == "light"
    assert choice["fullhd"]["groups"]["fullhd"]["eligible"] is eligible
    assert choice["selected_group"] == ("fullhd" if eligible else "light")
    with pytest.raises(ConfigError):
        select_board_protocol(rows[:57])


def test_fullhd_only_changes_size_and_retains_parent_evidence():
    from pitchside_ads.eval.football_selection import refinement_conditions, verify_lineage

    base = refinement_conditions("fragments")
    full = refinement_conditions("fullhd")
    assert base["imgsz"] == 1536 and full == {**base, "imgsz": 1920}
    with pytest.raises(ConfigError):
        refinement_conditions("native")
    parent = dict(group="union", seed=42, model="x", weights_sha256="y")
    row = dict(group="fullhd", seed=42, parent="x", parent_sha256="y", **full)
    stats = {"original": {"baseline_group": "ratio2"}}
    verify_lineage([parent, row], stats)
    for k, v in dict(
        imgsz=1536,
        phase=1,
        degrees=6.0,
        fragment_gain=0.0,
        background_gain=4.0,
        parent="w",
        parent_sha256="z",
    ).items():
        with pytest.raises(ConfigError):
            verify_lineage([parent, {**row, k: v}], stats)
    for key in full:
        with pytest.raises(ConfigError, match="原尺寸"):
            verify_lineage([parent, {k: v for k, v in row.items() if k != key}], stats)

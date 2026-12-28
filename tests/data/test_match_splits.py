"""按比赛的 k 折、时间和场景边界，全程走注册表。"""

from __future__ import annotations

from collections import Counter

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.config import parse_dataset_config
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.pipeline import settings_of
from pitchside_ads.data.split.registry import SPLITTERS
from pitchside_ads.data.split.service import split_samples


def _samples(n=6):
    return [Sample(f"g{i}/cam{j}/x.png", 32, 24, "no_objects") for i in range(n) for j in range(2)]


def _cfg(method, **params):
    return parse_dataset_config(
        {
            "name": "games",
            "classes": ["board"],
            "source": {"format": "voc", "dir": "games"},
            "split": {"method": method, "params": params},
        },
        name="games",
        where="test",
    )


def _folds():
    return {"folds": 3, "fold_map": [[f"g{i}", i % 3] for i in range(6)]}


def _times():
    return {
        "windows": [
            [f"g{i}", f"2026-01-0{i + 1}T10:00:00Z", f"2026-01-0{i + 1}T11:30:00Z"]
            for i in range(6)
        ],
        "val_from": "2026-01-03T18:00:00+08:00",
        "test_from": "2026-01-05T10:00:00Z",
    }


def _scenes():
    return {
        "scenes": [
            ["g0", "day", "train"],
            ["g1", "day", "train"],
            ["g2", "day", "val"],
            ["g3", "day", "test"],
            ["g4", "night", "test"],
            ["g5", "night", "test"],
        ]
    }


@pytest.mark.parametrize(
    ("method", "params"),
    [("kfold", _folds()), ("match-time", _times()), ("match-scene", _scenes())],
)
def test_groups_are_stable_and_frozen(method, params):
    samples = _samples()
    cfg = _cfg(method, **params)
    split = split_samples(cfg, samples).split
    assert split.params == settings_of(cfg)["split"]["params"]
    assert set(split.assignment.values()) == {"train", "val", "test"}
    assert all(
        split.assignment[f"g{i}/cam0/x.png"] == split.assignment[f"g{i}/cam1/x.png"]
        for i in range(6)
    )
    assert split_samples(cfg, samples[::-1], frozen_test=set(split.ids("test"))).split == split
    with pytest.raises(ConfigError, match="冻结名单"):
        split_samples(cfg, samples, frozen_test=set(split.ids("train")))
    with pytest.raises(ConfigError, match="已有分区"):
        split_samples(cfg, [*samples, Sample("g0/test/x.png", 32, 24, "no_objects")])


def test_each_game_tested_once():
    samples = _samples()
    splits = [split_samples(_cfg("kfold", fold=k, **_folds()), samples).split for k in range(3)]
    assert Counter(name for s in splits for name in s.ids("test")) == Counter(s.id for s in samples)
    assert all(s.ids("val") == splits[(i + 1) % 3].ids("test") for i, s in enumerate(splits))


def test_hash_fold_stable_when_new_matches_added():
    method = SPLITTERS.get("kfold")
    old = method(_samples(90))
    new = method(_samples(120))
    assert all(new[k] == part for k, part in old.items())


@pytest.mark.parametrize(
    "params",
    [
        {"folds": 2},
        {"folds": 8},
        {"folds": 4, "fold": 4},
        {**_folds(), "salt": "both"},
        {"folds": 3, "fold_map": [["g0", 0]]},
        {"folds": 3, "fold_map": [[f"g{i}", 1] for i in range(6)]},
    ],
)
def test_kfold_fails_closed(params):
    with pytest.raises(ConfigError):
        split_samples(_cfg("kfold", **params), _samples())


def test_chronological_boundary():
    params = _times()
    split = split_samples(_cfg("match-time", **params), _samples()).split
    assert [split.assignment[f"g{i}/cam0/x.png"] for i in range(6)] == [
        "train",
        "train",
        "val",
        "val",
        "test",
        "test",
    ]
    params["windows"][1][2] = params["val_from"]
    with pytest.raises(ConfigError, match="跨越"):
        split_samples(_cfg("match-time", **params), _samples())
    for value in ("2026-01-01", "2026-01-02T02:02:02", "bad"):
        with pytest.raises(ConfigError, match="时区"):
            split_samples(_cfg("match-time", **{**_times(), "test_from": value}), _samples())


def test_scenes_need_both_test_cohorts():
    params = _scenes()
    params["scenes"][4][2] = "train"
    with pytest.raises(ConfigError, match="迁移场景"):
        split_samples(_cfg("match-scene", **params), _samples())
    params = _scenes()
    params["scenes"][3][2] = "val"
    with pytest.raises(ConfigError, match="同时包含"):
        split_samples(_cfg("match-scene", **params), _samples())

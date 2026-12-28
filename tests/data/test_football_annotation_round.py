"""用独立授权摘要与合成图片复查预标闭环。"""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.cli.football_round import main
from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.data.convert import annotation_round as rounds
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.football.export_verify import digest
from pitchside_ads.models.prediction import Detection


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def pool(tmp_path):
    root = tmp_path / "pool"
    items = []
    for i, scores in enumerate(([0.95, 0.90], [0.51], [0.30], [], [0.80])):
        rgb = Image.new("RGB", (96, 48), (i * 12, 20, 30))
        sha = hashlib.sha256(b"96x48:")
        sha.update(rgb.tobytes())
        key = sha.hexdigest()
        name = f"m-{digest('a')[:16]}/{key[:24]}.png"
        path = root / "images" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        rgb.save(path)
        items.append(
            {
                "id": name,
                "status": "unlabeled",
                "split": "train",
                "match_id": "a",
                "original_sha256": hash_file(path),
                "pixels_sha256": key,
                "width": 96,
                "height": 48,
                "references": [{"manifest_sha256": "d" * 64}],
                "proposals": [
                    {"quad": [2, 2, 33, 2, 33, 16, 2, 16 + (s == 0.90)], "score": s} for s in scores
                ],
            }
        )
    write_json(
        root / "pool.json",
        {
            "schema": "football-feedback-v1",
            "approval_sha256": "c" * 64,
            "version": "development-01",
            "sources": {"d" * 64: {"match_id": "a", "use": "development"}},
            "items": items,
        },
    )
    return root, hash_file(root / "pool.json"), items


def _propose(pool, budget=5, *, name="round", **kwargs):
    root, pin, _ = pool
    folder = root.parent / name
    summary = rounds.propose(root, folder, pool_sha256=pin, budget=budget, **kwargs)
    plan = _json(folder / "plan.json")
    assert summary["plan_sha256"] == hash_file(folder / "plan.json")
    assert summary["overlap"] == len(set(plan["arms"]["active"]) & set(plan["arms"]["random"]))
    return folder, summary["plan_sha256"], plan


def _submitted(folder, arm="active"):
    tasks = _json(folder / arm / "tasks.json")
    for index, t in enumerate(tasks):
        t["annotations"] = [
            {
                "id": index + 1,
                "completed_by": {"id": 41, "email": "redacted@example.invalid"},
                "created_at": "2026-09-01T12:00:00Z",
                "result": deepcopy(t["predictions"][0]["result"]),
            }
        ]
    return tasks


def _review(pool, folder, pin, tasks, *, name="review", arm="active", **kwargs):
    root, _, _ = pool
    submitted = root.parent / f"{name}.json"
    write_json(submitted, tasks)
    return rounds.review(
        root, folder, root.parent / name, plan_sha256=pin, arm=arm, submitted=submitted, **kwargs
    )


def test_equal_budget_reproducible_and_uncertain_first(pool):
    root, _, rows = pool
    folder, pin, plan = _propose(pool, 2)
    assert plan["arms"]["active"] == [rows[i]["id"] for i in (1, 2)]
    assert plan["uncertainty"][rows[3]["id"]] == 0
    assert plan["uncertainty"][rows[1]["id"]] == pytest.approx(0.98)
    assert _propose(pool, 2, name="second")[1] == pin
    for arm, names in plan["arms"].items():
        assert len(set(names)) == 2
        tasks = _json(folder / arm / "tasks.json")
        assert all(t["annotations"] == [] for t in tasks)
        assert all(
            (folder / arm / "images" / n).read_bytes() == (root / "images" / n).read_bytes()
            for n in names
        )
        assert [t["data"]["image"] for t in tasks] == [f"/data/local-files/?d={n}" for n in names]
    with pytest.raises(PitchsideError):
        _propose(pool, 2)
    assert hash_file(folder / "plan.json") == pin


@pytest.mark.parametrize("bad", [0, -1, 6, True, 1.2])
def test_invalid_budget(pool, bad):
    with pytest.raises(PitchsideError):
        _propose(pool, bad)


def test_only_human_results_and_full_replay(pool, tmp_path):
    folder, pin, plan = _propose(pool)
    tasks = _submitted(folder)
    tasks[0]["predictions"] = []
    tasks.reverse()
    report = _review(pool, folder, pin, tasks)
    assert report == _json(tmp_path / "review/review.json")
    assert report["retained_objects"] == 5
    assert report["changed_images"] == report["added_objects"] == report["removed_objects"] == 0
    assert report["suspects"] == [] and report["recovered"] is None
    assert report["games"] == {"m-" + digest("a")[:16]: "a"}
    assert report["round_id"] == digest(plan)
    clean = tmp_path / "review/source"
    text = (clean / "annotations.json").read_text(encoding="utf-8")
    assert "predictions" not in text and "email" not in text and "score" not in text
    result = READERS.get("label_studio")(clean)
    assert len(result.samples) == 5 and sum(s.status == "no_objects" for s in result.samples) == 1
    assert {s.id for s in result.samples} == {"train/" + i for i in plan["arms"]["active"]}
    assert all(x["completed_by"] == "41" for x in report["reviewed"].values())


def test_duplicate_proposals_count_one_recovered(pool, tmp_path):
    folder, pin, _ = _propose(pool)
    tasks = _submitted(folder)
    duplicate = next(t for t in tasks if len(t["annotations"][0]["result"]) == 2)
    ann = duplicate["annotations"][0]
    ann["result"] = []
    initial = _review(pool, folder, pin, tasks, name="first")
    assert initial["changed_images"] == 1 and initial["changed_ratio"] == pytest.approx(0.2)
    assert len(initial["suspects"]) == 2 and initial["removed_objects"] == 2
    ann["result"] = duplicate["predictions"][0]["result"][:1]
    ann["updated_at"] = "2026-09-02T12:00:00Z"
    after = _review(pool, folder, pin, tasks, baseline=tmp_path / "first.json")
    assert (
        after["recovered"] == 1 and after["removed_objects"] == 1 and after["retained_objects"] == 4
    )
    assert after["baseline_fingerprint"] == initial["dataset_fingerprint"]
    assert len([s for s in after["suspects"] if s["manual_index"] is not None]) == 1
    with pytest.raises(PitchsideError):
        _review(
            pool,
            folder,
            pin,
            _json(tmp_path / "first.json"),
            name="reversed",
            baseline=tmp_path / "review.json",
        )


def test_edit_and_add(pool):
    folder, pin, _ = _propose(pool)
    tasks = _submitted(folder)
    shape = tasks[0]["annotations"][0]["result"][0]
    shape["value"]["points"][0][0] = 4.3
    empty = next(t for t in tasks if not t["annotations"][0]["result"])
    empty["annotations"][0]["result"] = [shape]
    report = _review(pool, folder, pin, tasks)
    assert report["changed_images"] == 2 and report["changed_ratio"] == pytest.approx(0.4)
    assert (
        report["removed_objects"] == 1
        and report["added_objects"] == 2
        and report["retained_objects"] == 4
    )


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "extra",
        "repeat",
        "skipped",
        "cancelled",
        "no_actor",
        "bad_time",
        "previous_time",
        "not_in_arm",
        "new_round",
        "bad_digest",
        "bad_class",
        "outside",
        "removed_data",
        "image_path",
        "pool_changed",
        "plan_changed",
        "no_pin",
        "no_choice",
        "issued_changed",
        "duplicate_annotation",
    ],
)
def test_reject_misbound_or_incomplete_submission(pool, tmp_path, failure):
    root, _, items = pool
    folder, pin, _ = _propose(pool, 2)
    tasks = _submitted(folder)
    first = tasks[0]
    ann = first["annotations"][0]
    shape = ann["result"][0]
    if failure == "missing":
        tasks.pop()
    if failure == "extra":
        tasks.append(deepcopy(first))
    if failure == "repeat":
        tasks[1] = deepcopy(first)
    if failure == "skipped":
        first["annotations"] = []
    if failure == "cancelled":
        ann["was_cancelled"] = True
    if failure == "no_actor":
        del ann["completed_by"]
    if failure == "bad_time":
        ann["created_at"] = "2026-09-01T12:00:00"
    if failure == "previous_time":
        ann["updated_at"] = "2026-08-01T12:00:00Z"
    if failure == "not_in_arm":
        first["data"]["arm"] = "random"
    if failure == "new_round":
        first["data"]["round_id"] = "b" * 64
    if failure == "bad_digest":
        first["data"]["original_sha256"] = "c" * 64
    if failure == "bad_class":
        shape["value"]["polygonlabels"] = ["unknown"]
    if failure == "outside":
        shape["value"]["points"][0][0] = -1
    if failure == "removed_data":
        del first["data"]
    if failure == "image_path":
        first["data"]["image"] = "../elsewhere.png"
    if failure == "pool_changed":
        (root / "images" / items[0]["id"]).write_bytes(b"changed")
    if failure == "duplicate_annotation":
        ann["result"].append(deepcopy(shape))
    if failure == "issued_changed":
        (folder / "active/images" / items[1]["id"]).write_bytes(b"changed")
    if failure == "plan_changed":
        with (folder / "plan.json").open("ab") as stream:
            stream.write(b" ")
    if failure == "no_pin":
        pin = None
    if failure == "no_choice":
        first["annotations"].append({**ann, "id": 135})
    with pytest.raises(PitchsideError):
        _review(pool, folder, pin, tasks)
    assert not (tmp_path / "review").exists()


def test_existing_input_dirs_are_preserved(pool, tmp_path):
    root, sha, _ = pool
    with pytest.raises(PitchsideError):
        rounds.propose(root, root / "bad", pool_sha256=sha, budget=2)
    with pytest.raises(PitchsideError):
        rounds.propose(root, tmp_path / "round", pool_sha256="0" * 64, budget=2)
    folder, pin, _ = _propose(pool, 1)
    file = folder / "active/tasks.json"
    with pytest.raises(PitchsideError):
        rounds.review(root, folder, folder / "bad", plan_sha256=pin, arm="active", submitted=file)
    assert not (folder / "bad").exists() and not (root / "bad").exists()


def test_archived_horizontal_detector_cpu_only(pool, tmp_path, monkeypatch):
    metadata = SimpleNamespace(
        task="detect",
        simulated=False,
        classes=["banner", "panel"],
        ref="test/1",
        dataset="train-v1",
    )
    fake = tmp_path / "fake.txt"
    fake.write_bytes(b"unit-test")
    entry = SimpleNamespace(card=metadata, weights=fake, dir=tmp_path)
    calls = []

    def predict(images):
        assert len(images) == 1 and images[0].size == (96, 48) and images[0].mode == "RGB"
        return [[Detection("banner", 0.91, 1, 1, 41, 22)]]

    def load(model, **kwargs):
        calls.append((model, kwargs))
        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(rounds, "find_model", lambda _: entry)
    monkeypatch.setattr(rounds, "verify_weights", lambda _: [])
    monkeypatch.setattr(rounds, "load_predictor", load)
    folder, pin, plan = _propose(pool, 2, model="fake")
    assert calls == [(entry, {"device": "cpu", "conf": 0.05})]
    assert plan["model"]["weights_sha256"] == hash_file(fake)
    tasks = _submitted(folder, "random")
    ann = tasks[0]["annotations"][0]
    value = ann["result"][0]["value"]
    assert value["rectanglelabels"] == ["banner"]
    value["rectanglelabels"] = ["panel"]
    report = _review(pool, folder, pin, tasks, arm="random")
    assert report["retained_objects"] == 1 and report["changed_images"] == 1
    assert report["suspects"][0]["reason"] == "class_conflict"
    metadata.simulated = True
    with pytest.raises(PitchsideError):
        _propose(pool, 2, name="simulated", model="fake")
    metadata.simulated = False
    metadata.task = "classify"
    with pytest.raises(PitchsideError):
        _propose(pool, 2, name="deny", model="fake")
    assert not (tmp_path / "deny").exists()


def test_command_line(pool, tmp_path):
    root, sha, _ = pool
    folder = tmp_path / "round"
    runner = CliRunner()
    args = ["propose", str(root), "--pool-sha256", sha, "--budget", "2", "--target", str(folder)]
    proposal = runner.invoke(main, args)
    assert proposal.exit_code == 0, proposal.output
    plan = hash_file(folder / "plan.json")
    assert plan in proposal.output
    file = tmp_path / "submitted.json"
    write_json(file, _submitted(folder, "random"))
    args = [
        "review",
        str(root),
        str(folder),
        "--plan-sha256",
        plan,
        "--arm",
        "random",
        "--submitted",
        str(file),
        "--target",
        str(tmp_path / "result"),
    ]
    result = runner.invoke(main, args)
    assert result.exit_code == 0 and "0/2" in result.output, result.output
    assert runner.invoke(main, args).exit_code != 0
    assert runner.invoke(main, [*args, "--iou", "0"]).exit_code != 0


def _merge(approved, games, root):
    from shutil import copytree

    copytree(approved, root / "reviewed")
    records = [
        {
            "id": "reviewed",
            "version": "round01",
            "rights": "fixture",
            "format": "label_studio",
            "classes": {"logo": "logo"},
            "games": {k: {"match": v, "broadcast": "reviewed"} for k, v in games.items()},
        }
    ]
    for i, (match, split) in enumerate((("b", "val"), ("c", "test"))):
        source = root / f"archive-{match}"
        images = source / "images" / split / "local"
        images.mkdir(parents=True)
        Image.new("RGB", (96, 48), (210, i * 36, 128)).save(images / "one.png")
        (source / "labels.csv").write_text(
            "image,label,x1,y1,x2,y2\n" + f"{split}/local/one.png,mark,1,1,30,10\n",
            encoding="utf-8",
        )
        records.append(
            {
                "id": source.name,
                "version": "locked",
                "rights": "fixture",
                "format": "csv",
                "classes": {"mark": "logo"},
                "games": {"local": {"match": match, "broadcast": "existing"}},
            }
        )
    spec = {
        "schema": "football-merge-v1",
        "matches": {"a": "train", "b": "val", "c": "test"},
        "sources": records,
        "classes": ["logo"],
    }
    write_json(root / "merge.json", spec)
    return spec


def test_reviewed_training_frames_keep_partition_when_merged(pool, tmp_path):
    folder, pin, _ = _propose(pool, 2)
    result = _review(pool, folder, pin, _submitted(folder))
    merged = tmp_path / "merged"
    spec = _merge(tmp_path / "review/source", result["games"], merged)
    reader = READERS.get("football_merge")
    source = reader(merged)
    assert len(source.samples) == 4 and source.audit["classes"] == {"logo": 4}
    assert len([s for s in source.samples if s.id.startswith("train/a/reviewed/")]) == 2
    spec["matches"].update(a="val", b="train")
    write_json(merged / "merge.json", spec)
    with pytest.raises(PitchsideError, match="历史分区"):
        reader(merged)


def _table(pin, budget, kind="selection"):
    records = {}
    for i, key in enumerate(
        {
            "selection": ["base", "active", "random"],
            "correction": ["base", "corrected"],
            "feedback": ["base", "feedback"],
        }[kind]
    ):
        records[key] = {
            "part": "val",
            "simulated": False,
            "class": "logo",
            "geometry": "quad",
            "threshold": 0.75,
            "iou": 0.5,
            "images": 500,
            "seed": 42,
            "training_run": "train-" + key,
            "evaluation_run": "eval-" + key,
            "training_version": "training@" + key,
            "metrics_sha256": digest(key),
            "validation_sha256": "e" * 64,
            "recipe_sha256": "f" * 64,
            "base_train_sha256": "d" * 64,
            "budget": 0 if not i and kind != "correction" else budget,
            "tp": [75, 82, 79][i],
            "fn": [25, 18, 21][i],
            "fp": [12, 5, 8][i],
        }
    return {
        "schema": "football-validation-counts-v1",
        "plan_sha256": pin,
        "kind": kind,
        "records": records,
    }


@pytest.mark.parametrize("kind", ["selection", "correction", "feedback"])
def test_compare_validation_counts(pool, tmp_path, kind):
    folder, pin, plan = _propose(pool, 2)
    table = tmp_path / "counts.json"
    write_json(table, _table(pin, plan["budget"], kind))
    result = rounds.compare(folder, table, tmp_path / "cmp", plan_sha256=pin)
    assert result == _json(tmp_path / "cmp/comparison.json")
    assert result["independently_verified"] is False and result["table_sha256"] == hash_file(table)
    if kind == "selection":
        delta = result["changes"]["active_vs_random"]
        assert delta["fp_decrease"] == 3 and delta["fp_per_1000_decrease"] == 6
        assert delta["f1_change"] == pytest.approx(164 / 187 - 158 / 187)
    else:
        assert next(iter(result["changes"].values()))["fp_decrease"] == 7


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("part", "test"),
        ("simulated", True),
        ("images", 499),
        ("geometry", "box"),
        ("threshold", 0.9),
        ("validation_sha256", "c" * 64),
        ("seed", 43),
        ("recipe_sha256", "d" * 64),
        ("budget", 3),
        ("tp", 87),
        ("fp", True),
        ("training_run", "train-base"),
        ("metrics_sha256", None),
        ("base_train_sha256", "0" * 64),
    ],
)
def test_comparison_rejects_different_conditions(pool, tmp_path, key, value):
    folder, pin, plan = _propose(pool, 2)
    table = tmp_path / "counts.json"
    data = _table(pin, plan["budget"])
    data["records"]["active"][key] = value
    write_json(table, data)
    with pytest.raises(PitchsideError):
        rounds.compare(folder, table, tmp_path / "cmp", plan_sha256=pin)
    assert not (tmp_path / "cmp").exists()


def test_selection_overlap_and_fp_only_cli(pool, tmp_path):
    folder, pin, plan = _propose(pool)
    table = tmp_path / "counts.json"
    write_json(table, _table(pin, plan["budget"]))
    with pytest.raises(PitchsideError, match="完全相同"):
        rounds.compare(folder, table, tmp_path / "cmp", plan_sha256=pin)
    data = _table(pin, plan["budget"], "feedback")
    for row in data["records"].values():
        row.update(tp=0, fn=0)
    write_json(table, data)
    result = CliRunner().invoke(
        main,
        [
            "compare",
            str(folder),
            str(table),
            "--plan-sha256",
            pin,
            "--target",
            str(tmp_path / "cmp"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "不可计算" in result.output and "误报减少 7" in result.output

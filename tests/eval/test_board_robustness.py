"""合成 RGB、布尔掩膜和 4×2 工作区。无模型权重、训练框架、真实图像或测试推理。"""

import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks
from pitchside_ads.eval import board_robustness as robust
from pitchside_ads.football import inference
from pitchside_ads.models.card import MODEL_JSON, write_card

HERE = Path(__file__).resolve()
boards = run_path(str(HERE.with_name("test_board_masks.py")))["boards"]


@pytest.fixture
def script(monkeypatch):
    scripts = HERE.parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts / "evaluate_board_robustness.py"))


@pytest.fixture
def validation(boards):
    return board_masks.evaluate_board_masks(
        boards.card.ref, thresholds=[0.2, 0.5, 0.8], device="cpu"
    )


class Runner:
    """只用文件身份区分原始两张黑图。固定返回验证阈值上的实例，避免调用推理框架。"""

    mask_device = "cpu"
    fail_clean = False

    def __init__(self):
        self.images = []
        self.calls = []
        self.params = []

    def load(self, entry, **params):
        self.params.append(params)
        return self

    def decode_rgb(self, path):
        assert path.parent.name == "valid"
        self.images.append(path.name)
        with Image.open(path) as image:
            return image.convert("RGB")

    def predict_masks(self, image):
        assert image.mode == "RGB" and image.size == (4, 2)
        self.calls.append(image.tobytes())
        mask = np.zeros((2, 4), dtype=bool)
        if self.images[-1] == "000.png":
            mask[0, : 1 if self.fail_clean else 2] = True
        return [("board", 0.8, mask), ("board", 0.79, ~mask)]


@pytest.fixture
def runner(monkeypatch):
    fake = Runner()
    monkeypatch.setattr(inference, "load_predictor", fake.load)
    return fake


def test_default_is_only_a_plan(script, workspace, monkeypatch):
    monkeypatch.setitem(script["main"].callback.__globals__, "evaluate", pytest.fail)
    before = fingerprint_folder(workspace)
    cli = CliRunner()
    out = cli.invoke(script["main"])
    plan = json.loads(out.output)
    assert out.exit_code == 0 and plan["plan_only"] is True
    assert plan["quick"]["max_images"] == 4 and len(plan["quick"]["cases"]) == 6
    assert plan["full"]["max_images"] is None and len(plan["full"]["cases"]) == 17
    for args in (["id"], ["--quick"], ["--quick", "--full", "id"], ["--part", "test"]):
        assert cli.invoke(script["main"], args).exit_code == 2
    assert fingerprint_folder(workspace) == before


def test_uniform_sample_selection():
    samples = [SimpleNamespace(id=str(i)) for i in reversed(range(9))]
    assert [s.id for s in robust.select_samples(samples, 4)] == ["0", "2", "5", "8"]
    assert len(robust.select_samples(samples, None)) == 9
    with pytest.raises(ConfigError):
        robust.select_samples(samples * 2, None)
    with pytest.raises(ConfigError):
        robust.protocol("test")


def test_repeatable_independent_levels_and_original_resolution():
    rgb = np.random.default_rng(32).integers(20, 235, (17, 23, 3), dtype=np.uint8)
    image = Image.fromarray(rgb.copy())
    plan = robust.protocol("full")
    seen = {}
    for case in plan["cases"]:
        changed, mask = robust.perturb(image, "valid/123.png", case)
        again, _ = robust.perturb(image, "valid/123.png", case)
        assert changed.mode == "RGB" and changed.size == image.size
        assert np.array_equal(changed, again)
        assert np.array_equal(image, rgb)
        if case["kind"] == "occlusion":
            width = (23 * case["value"] + 99) // 100
            assert mask.shape == (17, 23) and mask.sum() == width * 17
            assert np.all(np.asarray(changed)[mask] == 128)
            assert np.array_equal(np.asarray(changed)[~mask], rgb[~mask])
        else:
            assert mask is None
        seen[case["kind"], case["value"]] = np.asarray(changed)
    assert np.array_equal(seen["clean", None], rgb)
    assert np.array_equal(seen["brightness", 0.5], rgb // 2)
    assert not np.array_equal(seen["jpeg", 75], seen["jpeg", 25])
    assert not np.array_equal(seen["blur", 1], seen["blur", 4])
    other, _ = robust.perturb(image, "valid/124.png", {"kind": "noise", "value": 12})
    assert not np.array_equal(seen["noise", 12], other)
    a, b = [seen["noise", v].astype(int) - rgb for v in (4, 12)]
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99
    with pytest.raises(ConfigError):
        robust.perturb(image, "valid/123.png", {"kind": "jpeg", "value": 99})


def _bits(bits):
    return np.array([[c == "1" for c in bits]], dtype=bool)


def _pair(truth, clean, predicted, mask=None, changes=1, name="positive"):
    gt, src, pred = map(_bits, (truth, clean, predicted))
    occlusion = _bits(mask) if mask else None
    base = {"image": name, "scene": "board" if gt.any() else "empty"}
    cases = [
        {"kind": "clean", "value": None},
        {"kind": "occlusion" if mask else "blur", "value": 1},
    ]
    rows = [
        {**base, **cases[0], "changed_pixels": 0, **robust.score(gt, src, src)},
        {**base, **cases[1], "changed_pixels": changes, **robust.score(gt, src, pred, occlusion)},
    ]
    return rows, cases


def test_occlusion_pairs_identical_support_and_counts_new_false_positives():
    rows, cases = _pair("1100", "1100", "1101", "1000")
    empty, _ = _pair("0000", "0000", "0001", "1000", name="empty")
    baseline, occ = robust.summarize(rows + empty, cases)
    assert baseline["observed"]["global_iou"] == 1
    assert occ["observed"]["global_iou"] == 1 / 4
    assert occ["hit_images"] == occ["hidden_target_pixels"] == occ["occluded_fp_pixels"] == 1
    assert occ["occluded_pixels"] == 2 and occ["fully_hidden_images"] == 0
    assert occ["comparison"]["domain"] == "outside_occlusion"
    assert occ["comparison"]["clean_iou"] == 1
    assert occ["comparison"]["perturbed_iou"] == 1 / 3
    assert occ["comparison"]["drop_pp"] == pytest.approx(100 * 2 / 3)
    assert occ["scenes"]["board"]["comparison"]["drop_pp"] == 50
    assert occ["scenes"]["empty"]["observed"]["empty_fp_rate"] == 1
    assert occ["scenes"]["empty"]["comparison"]["drop_pp"] is None


@pytest.mark.parametrize(
    "truth,mask,changes,reason",
    [
        ("00", "10", 1, "no_positive"),
        ("01", "10", 1, "no_target_hit"),
        ("10", "10", 1, "no_visible_target"),
        ("11", None, 0, "unchanged_input"),
    ],
)
def test_invalid_comparisons_are_not_zero(truth, mask, changes, reason):
    rows, cases = _pair(truth, truth, "00", mask, changes)
    _, point = robust.summarize(rows, cases)
    assert point["comparison"]["drop_pp"] is None
    assert point["comparison"]["invalid_reason"] == reason
    if reason == "no_visible_target":
        assert point["fully_hidden_images"] == 1 and point["observed"]["global_iou"] is None


def test_improvement_unpaired_and_malformed_arrays():
    rows, cases = _pair("11", "10", "11")
    _, point = robust.summarize(rows, cases)
    assert point["comparison"]["drop_pp"] == -50.0
    with pytest.raises(ConfigError, match="配对"):
        robust.summarize(rows[:1], cases)
    for invalid in (np.zeros((1, 2), dtype=np.uint8), _bits("001"), np.array([True, False])):
        with pytest.raises(ConfigError, match="二维布尔"):
            robust.score(_bits("10"), _bits("00"), invalid)


@pytest.mark.parametrize("mode,n", [("quick", 6), ("full", 17)])
def test_complete_immutable_validation_pipeline(boards, validation, script, runner, mode, n):
    source = runs_dir() / validation["ref"]
    before = [fingerprint_folder(folder) for folder in (source, boards.root, boards.raw)]
    cli = CliRunner().invoke(script["main"], ["--" + mode, validation["ref"]])
    assert cli.exit_code == 0, (cli.output, cli.exception)
    result = json.loads(cli.output)
    folder = runs_dir() / result["ref"]
    record = read_json(folder / "run.json")
    report = read_json(folder / "metrics.json")
    rows = read_jsonl(folder / "frames.jsonl")
    assert result["ok"] and record["status"] == "succeeded"
    assert record["summary"]["metrics_sha256"] == hash_file(folder / "metrics.json")
    assert report["frames_sha256"] == hash_file(folder / "frames.jsonl")
    assert report["curves_sha256"] == hash_file(folder / "curves.svg")
    assert ElementTree.parse(folder / "curves.svg").getroot().tag.endswith("svg")
    assert report["part"] == "val" and report["validation"] == validation["ref"]
    assert report["sample_ids"] == ["valid/000.png", "valid/001.png"]
    assert report["threshold"] == 0.8 and report["params"] == validation["params"]
    assert runner.params == [validation["params"]]
    assert runner.images == ["000.png", "001.png"]
    assert report["archive_xor_pixels"] == 0 and report["same_device"] is True
    assert report["validation_replayed"] is (mode == "full")
    assert report["clean_global_iou"] == 1
    assert len(runner.calls) == len(rows) == result["inferences"] == n * 2
    assert len(report["series"]) == n
    assert robust.summarize(rows, report["plan"]["cases"]) == report["series"]
    assert rows[0]["image"] == "valid/000.png" and rows[0]["archive_xor_pixels"] == 0
    assert rows[n]["observed"]["iou"] is None
    for row in report["series"]:
        if row["kind"] == "occlusion":
            assert row["observed"]["global_iou"] == 0.5
            assert row["occluded_fp_pixels"] == 1
            assert row["comparison"]["drop_pp"] == 0
        if row["kind"] == "noise":
            assert row["changed_images"] == 2 and row["comparison"]["drop_pp"] == 0
    assert before == [fingerprint_folder(folder) for folder in (source, boards.root, boards.raw)]


def test_dense_mirror_retains_calibrated_parameters(boards, script, monkeypatch):
    boards.card.predictor = "board-union"
    write_card(boards.root, boards.card)
    args = []

    class Dense:
        mask_device = "cpu"

        def predict_probabilities(self, image):
            # 只用同一份纯合成概率图。空帧也有误报，按总交并计。
            output = np.zeros((2, 4), dtype=np.float32)
            output[0, :2] = 0.8
            return output

    def load(entry, **params):
        args.append(params)
        return Dense()

    monkeypatch.setattr(board_masks, "load_predictor", load)
    monkeypatch.setattr(inference, "load_predictor", load)
    val = board_masks.evaluate_board_masks(
        boards.card.ref, thresholds=[0.5, 0.8], device="cpu", hflip=True
    )
    result = script["evaluate"](val["ref"], "full")
    assert result["clean_global_iou"] == 0.5
    assert args == [{"device": "cpu", "imgsz": 320, "hflip": True}] * 2


def test_cpu_preview_distinguishes_device_drift(boards, script, runner, monkeypatch):
    original = boards.backend.predict

    def predict(self, source, **kwargs):
        output = original(self, source, **kwargs)
        output[0].boxes.conf.device = "cuda:0"  # 只改合成归档字符串，无 GPU 访问。
        return output

    monkeypatch.setattr(boards.backend, "predict", predict)
    archived = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.5, 0.8], device="0")
    runner.fail_clean = True
    result = script["evaluate"](archived["ref"], "quick")
    assert result["device"] == "cpu" and not result["same_device"]
    assert result["validation_replayed"] is False
    assert result["clean_global_iou"] == 0.5 and result["archive_xor_pixels"] == 1
    assert runner.params[0] == {**archived["params"], "device": "cpu"}
    report = read_json(runs_dir() / result["ref"] / "metrics.json")
    noise = next(r for r in report["series"] if r["kind"] == "noise")
    assert noise["comparison"]["clean_iou"] == 0.5
    assert noise["comparison"]["drop_pp"] == 0


@pytest.mark.parametrize("issue", ["clean", "device", "decode", "weights", "metadata"])
def test_failed_replay_produces_no_scores(boards, validation, script, runner, issue):
    if issue == "clean":
        runner.fail_clean = True
    elif issue == "device":
        runner.mask_device = "cuda:0"
    elif issue == "decode":
        runner.decode_rgb = lambda path: Image.new("RGB", (3, 2))
    else:
        original = runner.predict_masks

        def edit(image):
            if issue == "weights":
                (boards.root / "best.pt").write_bytes(b"changed")
            else:
                train = read_json(boards.root / "run.json")
                train["summary"]["simulated"] = True
                write_json(boards.root / "run.json", train)
            return original(image)

        runner.predict_masks = edit
    with pytest.raises(PitchsideError):
        script["evaluate"](validation["ref"], "full")
    (failed,) = (runs_dir() / "board-fixture" / robust.STAGE).iterdir()
    assert read_json(failed / "run.json")["status"] == "failed"
    assert not any((failed / f).exists() for f in ("metrics.json", "frames.jsonl", "curves.svg"))


@pytest.mark.parametrize("bad", ["test", "../mask-eval/20261212-010203-ffff", "foo/bar", "train"])
def test_reject_unqualified_references_before_gate(script, bad, monkeypatch):
    monkeypatch.setattr(robust, "check_gate", pytest.fail)
    outcome = CliRunner().invoke(script["main"], ["--full", bad])
    assert outcome.exit_code == 1 and json.loads(outcome.output)["ok"] is False


@pytest.mark.parametrize(
    "issue",
    ["test", "calibration", "train_simulated", "card_simulated", "legacy", "stale", "relabel"],
)
def test_reject_cross_partition_simulation_or_tamper(
    boards, validation, script, runner, issue, monkeypatch
):
    folder = runs_dir() / validation["ref"]
    info = read_json(folder / "run.json")
    if issue == "test":
        info["summary"]["part"] = "test"
    elif issue == "calibration":
        info["inputs"]["calibration"] = validation["ref"]
    elif issue == "train_simulated":
        train = read_json(boards.root / "run.json")
        train["summary"]["simulated"] = True
        write_json(boards.root / "run.json", train)
    elif issue == "card_simulated":
        card = read_json(boards.root / MODEL_JSON)
        card["simulated"] = True
        write_json(boards.root / MODEL_JSON, card)
    elif issue == "stale":
        Image.new("L", (4, 2)).save(folder / "masks/valid/000.png")
    else:
        if issue == "legacy":
            del validation["masks_fp"], validation["predictions_sha256"]
        else:
            validation["thresholds_from"] = "board-fixture/mask-eval/20261214-000001-aaaa"
        write_json(folder / "metrics.json", validation)
        info["summary"]["metrics_sha256"] = hash_file(folder / "metrics.json")
    write_json(folder / "run.json", info)
    if issue != "stale":
        monkeypatch.setattr(robust, "check_gate", pytest.fail)
    with pytest.raises(PitchsideError):
        script["evaluate"](validation["ref"], "quick")
    assert not runner.images and not runner.params
    assert not (runs_dir() / "board-fixture" / robust.STAGE).exists()


def test_random_counts_match_boolean_sets_without_mutating_source():
    rng = np.random.default_rng(514)

    def pixels(arr):
        return set(np.flatnonzero(arr))

    for _ in range(40):
        truth, clean, pred, stripe = rng.random((4, 17, 23)) < 0.3
        original = [a.copy() for a in (truth, clean, pred, stripe)]
        result = robust.score(truth, clean, pred, stripe)
        gt, base, output, hidden = map(pixels, original)
        visible = gt - hidden
        for name, selected in (
            ("observed", output),
            ("paired_clean", base - hidden),
            ("paired_perturbed", output - hidden),
        ):
            counts = result[name]
            assert counts["target_pixels"] == len(visible)
            assert counts["predicted_pixels"] == len(selected)
            assert counts["intersection"] == len(visible & selected)
            assert counts["union"] == len(visible | selected)
        assert result["occluded_fp_pixels"] == len(output & hidden)
        assert result["hidden_target_pixels"] == len(gt & hidden)
        for array, saved in zip((truth, clean, pred, stripe), original, strict=True):
            assert np.array_equal(array, saved)


def test_does_not_decode_other_splits(boards, validation, script, runner, monkeypatch):
    opened = []
    original = Image.open

    def audited(path, *args, **kwargs):
        if isinstance(path, Path):
            assert {"train", "test"}.isdisjoint(path.parts)
            opened.append(path.as_posix())
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", audited)
    result = script["evaluate"](validation["ref"], "quick")
    assert result["images"] == 2
    assert any("/val/images/valid/" in path for path in opened)
    assert any("/labels/valid/" in path for path in opened)
    assert any("/masks/valid/" in path for path in opened)


def test_changed_partition_is_rejected_before_inference(validation, script, runner, monkeypatch):
    def wrong_gate(model, *, part):
        assert part == "val"
        return SimpleNamespace(part="test")

    monkeypatch.setattr(robust, "check_gate", wrong_gate)
    with pytest.raises(ConfigError, match="验证分区"):
        script["evaluate"](validation["ref"], "full")
    assert not runner.params


def test_invalid_levels_break_curve_and_untrusted_identity_is_escaped():
    series = [{"kind": "clean", "observed": {"global_iou": 0.5, "positive_images": 1}}]
    for value, drop in [(4, -2), (12, None), (24, 3)]:
        series.append({"kind": "noise", "value": value, "comparison": {"drop_pp": drop}})
    chart = robust.curves({"images": 2, "mode": "full", "ref": "a&<b>", "series": series})
    root = ElementTree.fromstring(chart)
    assert "a&amp;&lt;b&gt;" in chart and "-2.00" in chart and "3.00" in chart
    assert len([p for p in root.iter() if p.get("stroke") == "#17736b"]) == 1
    ref = "w" * 64 + "/mask-robustness/20261212-010203-1234"
    wide = robust.curves({"images": 2, "mode": "quick", "ref": ref, "series": series})
    assert f"{ref}</title>" in wide and "…" in wide

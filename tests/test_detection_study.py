import json
from pathlib import Path

import pytest
import torch

from thermal_flow.datasets.boxed import BoxedPairs
from thermal_flow.experiments.detection_study import (
    ARMS,
    DetectionStudyConfig,
    main,
    mixing_weights,
    read_rows,
    run_detection_study,
    summary_table,
    training_set,
)


def _config(root: Path, out: Path, **overrides) -> DetectionStudyConfig:
    values = {
        "root": str(root),
        "output_dir": str(out),
        "sizes": (3,),
        "seeds": (0,),
        "synthetic_images": 4,
        "pool": 12,
        "test_images": 6,
        "image_size": 64,
        "detector_size": 64,
        "detector_iterations": 2,
        "detector_batch_size": 2,
        "eval_batch_size": 4,
        "translator_steps": 2,
        "translator_batch_size": 2,
        "translator_crop": 32,
        "base_channels": 8,
        "device": "cpu",
        "pretrained_backbone": False,
        "amp": False,
    }
    values.update(overrides)
    return DetectionStudyConfig(**values)


@pytest.fixture
def parts(llvip_root: Path) -> tuple[BoxedPairs, BoxedPairs]:
    pool = BoxedPairs.from_folder(llvip_root, "train", image_size=16)
    return pool.take([0, 1, 2]), pool.take([3, 4, 5, 6])


def test_the_real_arm_trains_on_the_real_pairs_only(parts):
    real, scenes = parts

    images, boxes, weights = training_set("real", real, scenes, None)

    assert torch.equal(images, real.thermal)
    assert boxes == real.boxes
    assert weights is None


@pytest.mark.parametrize("arm", ["gray", "cnn", "flow"])
def test_synthetic_arms_add_the_translated_scenes_with_their_boxes(parts, arm):
    real, scenes = parts
    synthetic = torch.full((4, 3, 16, 16), 99, dtype=torch.uint8)

    images, boxes, weights = training_set(arm, real, scenes, synthetic)

    assert len(images) == len(boxes) == len(weights) == 7
    assert torch.equal(images[:3], real.thermal)
    assert torch.equal(images[3:], synthetic)
    assert boxes == real.boxes + scenes.boxes


def test_the_oracle_arm_adds_the_real_thermal_of_the_same_scenes(parts):
    real, scenes = parts

    images, boxes, weights = training_set("oracle", real, scenes, None)

    assert torch.equal(images[3:], scenes.thermal)
    assert boxes == real.boxes + scenes.boxes
    assert len(weights) == 7


def test_the_visible_arm_uses_no_thermal_image_at_all(parts):
    real, scenes = parts

    images, boxes, weights = training_set("rgb", real, scenes, None)

    assert torch.equal(images, scenes.rgb)
    assert boxes == scenes.boxes
    assert weights is None


def test_a_synthetic_arm_without_images_is_an_error(parts):
    real, scenes = parts

    with pytest.raises(ValueError, match="needs synthetic images"):
        training_set("flow", real, scenes, None)


def test_added_images_share_what_the_real_share_leaves(parts):
    real, scenes = parts
    synthetic = torch.zeros(4, 3, 16, 16, dtype=torch.uint8)

    _, _, weights = training_set("flow", real, scenes, synthetic, real_share=0.25)

    assert weights[:3].sum().item() == pytest.approx(0.25)
    assert weights[3:].sum().item() == pytest.approx(0.75)


def test_mixing_weights_spread_each_share_evenly_over_its_images():
    weights = mixing_weights(2, 8, 0.5)

    assert weights.tolist() == pytest.approx([0.25] * 2 + [0.0625] * 8)
    assert weights.sum().item() == pytest.approx(1.0)


def test_a_real_share_of_one_ignores_the_added_images():
    weights = mixing_weights(3, 5, 1.0)

    assert weights[3:].sum().item() == 0
    assert weights[:3].sum().item() == pytest.approx(1.0)


@pytest.mark.parametrize("share", [0.0, -0.1, 1.5])
def test_mixing_weights_reject_a_share_outside_the_unit_interval(share):
    with pytest.raises(ValueError, match="real_share"):
        mixing_weights(3, 5, share)


def _row(arm: str, size: int, seed: int, **values: float) -> dict:
    row = {"arm": arm, "num_samples": size, "seed": seed}
    row.update({"map_50": 0.1, "map_50_95": 0.05, "recall": 0.5, "precision": 0.5})
    row.update(values)
    return row


def test_summary_table_averages_the_seeds_and_shows_the_spread():
    rows = [
        _row("real", 10, 0, map_50=0.2, map_50_95=0.1, recall=0.5, precision=0.3),
        _row("real", 10, 1, map_50=0.4, map_50_95=0.3, recall=0.7, precision=0.5),
        _row("rgb", 0, 0, map_50=0.1),
    ]

    lines = summary_table(rows).splitlines()

    assert len(lines) == 4
    assert lines[2] == (
        "| 0 | visible images only (no thermal) | 1 | 0.100 | - | 0.050 | 0.500 | 0.500 |"
    )
    assert lines[3] == (
        "| 10 | real thermal only | 2 | 0.300 (0.200 to 0.400) | - | 0.200 | 0.600 | 0.400 |"
    )


def test_summary_table_gives_the_change_against_the_real_only_detector_of_each_seed():
    rows = [
        _row("real", 10, 0, map_50=0.30),
        _row("real", 10, 1, map_50=0.50),
        _row("flow", 10, 0, map_50=0.40),
        _row("flow", 10, 1, map_50=0.45),
        _row("flow", 100, 0, map_50=0.70),
    ]

    lines = summary_table(rows, ("real", "flow")).splitlines()[2:]

    cells = [[c.strip() for c in line.split("|")[1:-1]] for line in lines]
    by_key = {(c[0], c[1]): c[4] for c in cells}
    # flow minus real: +0.10 for seed 0 and -0.05 for seed 1, mean +0.025
    assert by_key[("10", "+ Flow Matching translation")] == "+0.025"
    # no real-only run at 100 pairs, nothing to compare with
    assert by_key[("100", "+ Flow Matching translation")] == "-"
    assert by_key[("10", "real thermal only")] == "-"


def test_summary_table_follows_the_order_of_the_arms():
    rows = [_row("flow", 10, 0), _row("real", 10, 0), _row("gray", 10, 0)]

    lines = summary_table(rows, ("real", "gray", "flow")).splitlines()[2:]

    assert [line.split("|")[2].strip() for line in lines] == [
        "real thermal only",
        "+ grayscale of the visible images",
        "+ Flow Matching translation",
    ]


def test_read_rows_of_a_missing_file_is_empty(tmp_path: Path):
    assert read_rows(tmp_path / "nothing.jsonl") == []


def test_study_runs_every_arm_and_writes_the_outputs(llvip_root: Path, tmp_path: Path):
    out = tmp_path / "out"

    rows = run_detection_study(_config(llvip_root, out))

    assert [r["arm"] for r in rows] == list(ARMS)
    by_arm = {r["arm"]: r for r in rows}
    assert {a: r["train_images"] for a, r in by_arm.items()} == {
        "real": 3,
        "gray": 7,
        "cnn": 7,
        "flow": 7,
        "oracle": 7,
        "rgb": 4,
    }
    assert by_arm["rgb"]["num_samples"] == 0
    assert all(r["num_samples"] == 3 for a, r in by_arm.items() if a != "rgb")
    assert by_arm["real"]["translator_seconds"] == 0
    for row in rows:
        assert 0 <= row["map_50"] <= 1
        assert 0 <= row["recall"] <= 1
        assert row["iterations"] == 2

    assert read_rows(out / "rows.jsonl") == rows
    assert json.loads((out / "study.json").read_text()) == rows
    assert (out / "study.md").read_text() == summary_table(rows)
    assert json.loads((out / "config.json").read_text())["real_share"] == 0.5
    for name in ("boxes_check.png", "grid_cnn_3.png", "grid_flow_3.png"):
        assert (out / name).exists()
    assert not (out / "grid_gray_3.png").exists()


def test_the_visible_arm_runs_once_per_seed_not_once_per_size(llvip_root: Path, tmp_path: Path):
    config = _config(llvip_root, tmp_path / "out", sizes=(2, 3), arms=("real", "rgb"))

    rows = run_detection_study(config)

    assert [(r["arm"], r["num_samples"]) for r in rows] == [("real", 2), ("rgb", 0), ("real", 3)]


def test_a_second_call_runs_only_the_arms_that_are_missing(llvip_root: Path, tmp_path: Path):
    out = tmp_path / "out"
    first = run_detection_study(_config(llvip_root, out, arms=("real",)))

    rows = run_detection_study(_config(llvip_root, out, arms=("real", "gray")))

    assert [r["arm"] for r in rows] == ["real", "gray"]
    assert rows[0] == first[0]
    assert len((out / "rows.jsonl").read_text().splitlines()) == 2


def test_two_seeds_give_two_rows_per_arm(llvip_root: Path, tmp_path: Path):
    config = _config(llvip_root, tmp_path / "out", seeds=(0, 1), arms=("real",))

    rows = run_detection_study(config)

    assert [(r["arm"], r["seed"]) for r in rows] == [("real", 0), ("real", 1)]


def test_a_pool_that_is_too_small_is_an_error(llvip_root: Path, tmp_path: Path):
    config = _config(llvip_root, tmp_path / "out", synthetic_images=20)

    with pytest.raises(ValueError, match="23 are needed"):
        run_detection_study(config)


def test_an_unknown_arm_is_an_error(llvip_root: Path, tmp_path: Path):
    config = _config(llvip_root, tmp_path / "out", arms=("real", "magic"))

    with pytest.raises(ValueError, match="magic"):
        run_detection_study(config)


def test_cli_entry_point(llvip_root: Path, tmp_path: Path):
    out = tmp_path / "cli"

    main(
        [
            "--root",
            str(llvip_root),
            "--output",
            str(out),
            "--sizes",
            "3",
            "--seeds",
            "0",
            "--arms",
            "real",
            "gray",
            "--synthetic-images",
            "4",
            "--pool",
            "12",
            "--test-images",
            "6",
            "--image-size",
            "64",
            "--detector-size",
            "64",
            "--detector-iterations",
            "2",
            "--detector-batch-size",
            "2",
            "--real-share",
            "0.3",
            "--translator-steps",
            "2",
            "--base-channels",
            "8",
            "--device",
            "cpu",
            "--no-pretrained-backbone",
            "--no-amp",
        ]
    )

    assert [r["arm"] for r in json.loads((out / "study.json").read_text())] == ["real", "gray"]
    assert json.loads((out / "config.json").read_text())["real_share"] == 0.3

"""Does synthetic thermal help a pedestrian detector?

A detector is trained on N real thermal images with their boxes and, in most runs, on more
images made from the visible camera: the same scenes as grayscale, as thermal by a translator
trained on the N pairs only (CNN or Flow Matching), or as real thermal (an upper bound). The N
real images always make up a fixed share of every batch, so that a thousand added images cannot
drown ten real ones. Every detector is scored on the same real thermal test images.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
from torchvision.utils import draw_bounding_boxes, make_grid, save_image

from thermal_flow.datasets.boxed import BoxedPairs
from thermal_flow.device import get_device
from thermal_flow.evaluation.detection import evaluate_detector
from thermal_flow.experiments.detector import (
    build_detector,
    detect,
    make_targets,
    train_detector,
)
from thermal_flow.experiments.study import fit_method
from thermal_flow.experiments.synthetic import CropPairs, luminance, translate
from thermal_flow.visualization.qualitative import save_comparison_grid

ARMS = ("real", "gray", "cnn", "flow", "oracle", "rgb")
LABELS = {
    "real": "real thermal only",
    "gray": "+ grayscale of the visible images",
    "cnn": "+ CNN translation",
    "flow": "+ Flow Matching translation",
    "oracle": "+ real thermal of the same scenes",
    "rgb": "visible images only (no thermal)",
}
_TRANSLATORS = {"cnn": "cnn", "flow": "flow_matching"}
_SYNTHETIC_ARMS = ("gray", "cnn", "flow")
TRANSLATE_BATCH_SIZE = 32


@dataclass
class DetectionStudyConfig:
    root: str
    output_dir: str
    sizes: tuple[int, ...] = (10, 100)
    seeds: tuple[int, ...] = (0, 1)
    arms: tuple[str, ...] = ARMS
    synthetic_images: int = 1000
    pool: int = 2000
    test_images: int = 1000
    image_size: int = 256
    detector_size: int = 384
    detector_iterations: int = 1200
    detector_batch_size: int = 16
    detector_lr: float = 0.01
    real_share: float = 0.5
    eval_batch_size: int = 32
    translator_steps: int = 2000
    translator_batch_size: int = 16
    translator_crop: int | None = 128
    translator_lr: float = 2e-4
    base_channels: int = 64
    device: str | None = None
    pretrained_backbone: bool = True
    amp: bool = True


def save_boxes_check(data: BoxedPairs, path: Path, count: int = 4) -> None:
    """Save the first real thermal images with their boxes drawn, to check that the boxes
    follow the resize.
    """
    tiles = [
        draw_bounding_boxes(image, box, colors="red", width=1)
        for image, box in zip(data.thermal[:count], data.boxes[:count], strict=True)
    ]
    save_image(make_grid(torch.stack(tiles).float() / 255, nrow=count), path)


def mixing_weights(real_count: int, added_count: int, real_share: float) -> torch.Tensor:
    """Sampling probabilities for `real_count` real images followed by `added_count` added
    ones: the real images share `real_share` of each batch, the added ones the rest.
    """
    if not 0 < real_share <= 1:
        raise ValueError(f"real_share must be in (0, 1], got {real_share}")
    return torch.cat(
        [
            torch.full((real_count,), real_share / real_count),
            torch.full((added_count,), (1 - real_share) / added_count),
        ]
    )


def training_set(
    arm: str,
    real: BoxedPairs,
    scenes: BoxedPairs,
    synthetic: torch.Tensor | None,
    real_share: float = 0.5,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
    """The images, boxes and sampling weights (None for uniform) a detector trains on in one arm."""
    if arm == "real":
        return real.thermal, real.boxes, None
    if arm == "rgb":
        return scenes.rgb, scenes.boxes, None
    if arm == "oracle":
        added = scenes.thermal
    elif synthetic is None:
        raise ValueError(f"arm {arm!r} needs synthetic images")
    else:
        added = synthetic
    weights = mixing_weights(len(real), len(added), real_share)
    return torch.cat([real.thermal, added]), real.boxes + scenes.boxes, weights


def make_synthetic(
    arm: str,
    real: BoxedPairs,
    scenes: BoxedPairs,
    test: BoxedPairs,
    config: DetectionStudyConfig,
    device: torch.device,
    seed: int,
    grid_path: Path | None,
) -> tuple[torch.Tensor, float]:
    """Thermal images for the visible `scenes`, and the seconds it took.

    The translators see only the `real` pairs. With a `grid_path`, the translation of the
    first test images is saved as a qualitative grid.
    """
    if arm == "gray":
        return luminance(scenes.rgb), 0.0

    start = time.perf_counter()
    data = CropPairs(real.rgb, real.thermal, config.translator_crop)
    _, predict = fit_method(
        _TRANSLATORS[arm],
        data,
        config.translator_steps,
        config.translator_batch_size,
        config.translator_lr,
        config.base_channels,
        device,
        seed,
    )
    images = translate(predict, scenes.rgb, TRANSLATE_BATCH_SIZE, device)
    seconds = time.perf_counter() - start
    if grid_path is not None:
        shown = translate(predict, test.rgb[:4], TRANSLATE_BATCH_SIZE, device)
        save_comparison_grid(
            test.rgb[:4].float() / 255,
            test.thermal[:4].float() / 255,
            shown.float() / 255,
            grid_path,
        )
    return images, seconds


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _spread(values: list[float]) -> str:
    mean = sum(values) / len(values)
    if len(values) == 1:
        return f"{mean:.3f}"
    return f"{mean:.3f} ({min(values):.3f} to {max(values):.3f})"


def _change_against_real(rows: list[dict], arm: str, size: int) -> str:
    """Mean over seeds of the mAP@50 of `arm` minus the mAP@50 of the real-only detector of the
    same seed and number of pairs ("-" when there is nothing to compare with).
    """
    if arm in ("real", "rgb"):
        return "-"
    real = {r["seed"]: r["map_50"] for r in rows if r["arm"] == "real" and r["num_samples"] == size}
    changes = [
        r["map_50"] - real[r["seed"]]
        for r in rows
        if r["arm"] == arm and r["num_samples"] == size and r["seed"] in real
    ]
    return f"{sum(changes) / len(changes):+.3f}" if changes else "-"


def summary_table(rows: list[dict], arms: tuple[str, ...] = ARMS) -> str:
    """Markdown table of the mean over seeds of each arm and number of real pairs: mAP@50 with
    its range over the seeds, its change against the real-only detector of the same seed, and
    the other scores.
    """
    lines = [
        "| real pairs | training data | seeds | mAP@50 (range) | change vs real only "
        "| mAP@50:95 | recall | precision |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for size in sorted({row["num_samples"] for row in rows}):
        for arm in arms:
            group = [r for r in rows if r["arm"] == arm and r["num_samples"] == size]
            if not group:
                continue

            keys = ("map_50_95", "recall", "precision")
            means = {key: sum(r[key] for r in group) / len(group) for key in keys}
            lines.append(
                f"| {size} | {LABELS[arm]} | {len(group)} "
                f"| {_spread([r['map_50'] for r in group])} "
                f"| {_change_against_real(rows, arm, size)} | {means['map_50_95']:.3f} "
                f"| {means['recall']:.3f} | {means['precision']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def run_detection_study(config: DetectionStudyConfig) -> list[dict]:
    unknown = set(config.arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms {sorted(unknown)}, expected some of {ARMS}")
    device = get_device(config.device)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pool = BoxedPairs.from_folder(config.root, "train", config.image_size, config.pool)
    test = BoxedPairs.from_folder(config.root, "test", config.image_size, config.test_images)
    needed = max(config.sizes) + config.synthetic_images
    if len(pool) < needed:
        raise ValueError(f"the pool has {len(pool)} pairs, {needed} are needed")
    save_boxes_check(test, out / "boxes_check.png")

    rows_path = out / "rows.jsonl"
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))
    rows = read_rows(rows_path)
    done = {(r["arm"], r["num_samples"], r["seed"]) for r in rows}
    test_images = list(test.thermal)
    test_targets = make_targets(test.boxes)

    for size in config.sizes:
        for seed in config.seeds:
            # The visible-only detector does not use the real pairs: one run per seed.
            pending = [
                arm
                for arm in config.arms
                if (arm, 0 if arm == "rgb" else size, seed) not in done
                and (arm != "rgb" or size == config.sizes[0])
            ]
            if not pending:
                continue
            order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))
            real = pool.take(order[:size].tolist())
            scenes = pool.take(order[size : size + config.synthetic_images].tolist())

            synthetic: dict[str, torch.Tensor] = {}
            translator_seconds: dict[str, float] = {}
            for arm in pending:
                if arm in _SYNTHETIC_ARMS and arm not in synthetic:
                    grid = out / f"grid_{arm}_{size}.png" if seed == config.seeds[0] else None
                    synthetic[arm], translator_seconds[arm] = make_synthetic(
                        arm, real, scenes, test, config, device, seed, grid
                    )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                images, boxes, weights = training_set(
                    arm, real, scenes, synthetic.get(arm), config.real_share
                )
                torch.manual_seed(seed)
                model = build_detector(config.detector_size, config.pretrained_backbone)
                start = time.perf_counter()
                final_loss = train_detector(
                    model,
                    images,
                    boxes,
                    config.detector_iterations,
                    config.detector_batch_size,
                    config.detector_lr,
                    seed,
                    device,
                    config.amp,
                    weights,
                )
                seconds = time.perf_counter() - start
                metrics = evaluate_detector(
                    partial(detect, model, batch_size=config.eval_batch_size, device=device),
                    test_images,
                    test_targets,
                )
                row = {
                    "arm": arm,
                    "num_samples": 0 if arm == "rgb" else size,
                    "seed": seed,
                    "train_images": len(images),
                    "iterations": config.detector_iterations,
                    "translator_seconds": round(translator_seconds.get(arm, 0.0), 1),
                    "detector_seconds": round(seconds, 1),
                    "final_loss": round(final_loss, 4),
                    **metrics,
                }
                print(row, flush=True)
                with rows_path.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                rows.append(row)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    (out / "study.json").write_text(json.dumps(rows, indent=2))
    (out / "study.md").write_text(summary_table(rows, config.arms))
    return rows


def _build_parser() -> argparse.ArgumentParser:
    defaults = DetectionStudyConfig(root="", output_dir="")
    parser = argparse.ArgumentParser(description="Does synthetic thermal help a detector?")
    parser.add_argument(
        "--root", required=True, help="LLVIP in the paired layout, with annotations"
    )
    parser.add_argument("--output", default="results/llvip_detection")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(defaults.sizes))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(defaults.seeds))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(defaults.arms))
    parser.add_argument("--synthetic-images", type=int, default=defaults.synthetic_images)
    parser.add_argument("--pool", type=int, default=defaults.pool)
    parser.add_argument("--test-images", type=int, default=defaults.test_images)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--detector-size", type=int, default=defaults.detector_size)
    parser.add_argument("--detector-iterations", type=int, default=defaults.detector_iterations)
    parser.add_argument("--detector-batch-size", type=int, default=defaults.detector_batch_size)
    parser.add_argument("--detector-lr", type=float, default=defaults.detector_lr)
    parser.add_argument(
        "--real-share",
        type=float,
        default=defaults.real_share,
        help="Share of each batch taken from the real pairs when images are added",
    )
    parser.add_argument("--translator-steps", type=int, default=defaults.translator_steps)
    parser.add_argument(
        "--translator-crop",
        type=int,
        default=defaults.translator_crop,
        help="Side of the random crops the translators train on, 0 for the full image",
    )
    parser.add_argument("--base-channels", type=int, default=defaults.base_channels)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--no-pretrained-backbone", action="store_true", help="Start the backbone from scratch"
    )
    parser.add_argument("--no-amp", action="store_true", help="Train in full precision on CUDA")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    config = DetectionStudyConfig(
        root=args.root,
        output_dir=args.output,
        sizes=tuple(args.sizes),
        seeds=tuple(args.seeds),
        arms=tuple(args.arms),
        synthetic_images=args.synthetic_images,
        pool=args.pool,
        test_images=args.test_images,
        image_size=args.image_size,
        detector_size=args.detector_size,
        detector_iterations=args.detector_iterations,
        detector_batch_size=args.detector_batch_size,
        detector_lr=args.detector_lr,
        real_share=args.real_share,
        translator_steps=args.translator_steps,
        translator_crop=args.translator_crop or None,
        base_channels=args.base_channels,
        device=args.device,
        pretrained_backbone=not args.no_pretrained_backbone,
        amp=not args.no_amp,
    )
    run_detection_study(config)


if __name__ == "__main__":
    main()

"""The downstream pedestrian detector: a small torchvision Faster R-CNN, trained on whichever
thermal images a run provides and scored on real thermal images.
"""

from __future__ import annotations

import math

import torch
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.detection import FasterRCNN, fasterrcnn_mobilenet_v3_large_fpn

from thermal_flow.evaluation.detection import Detections

PERSON = 1  # label 0 is the background in the torchvision detection API


def build_detector(input_size: int, pretrained_backbone: bool = True) -> FasterRCNN:
    """Faster R-CNN with a MobileNetV3 feature pyramid and one foreground class.

    The model rescales every image to `input_size` pixels, so small pedestrians get a larger
    feature map than the stored image would give. Only the backbone starts from ImageNet
    weights; the detection heads start from scratch.
    """
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    return fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=weights,
        num_classes=2,
        min_size=input_size,
        max_size=input_size,
    )


def make_targets(boxes: list[torch.Tensor]) -> Detections:
    """Targets in the torchvision format: every box is a pedestrian."""
    return [
        {"boxes": box, "labels": torch.full((len(box),), PERSON, dtype=torch.int64)}
        for box in boxes
    ]


def flip_horizontally(
    image: torch.Tensor, boxes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror a (C, H, W) image and its (n, 4) boxes left to right."""
    width = image.shape[-1]
    flipped = torch.stack(
        [width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], dim=1
    )
    return image.flip(-1), flipped


def _learning_rate_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def draw_indices(
    generator: torch.Generator,
    count: int,
    batch_size: int,
    weights: torch.Tensor | None = None,
) -> list[int]:
    """Indices of one batch, drawn with replacement: uniformly, or with probabilities
    proportional to `weights`.
    """
    if weights is None:
        return torch.randint(count, (batch_size,), generator=generator).tolist()
    if len(weights) != count:
        raise ValueError(f"{len(weights)} weights for {count} images")
    return torch.multinomial(weights, batch_size, replacement=True, generator=generator).tolist()


def train_detector(
    model: FasterRCNN,
    images: torch.Tensor,
    boxes: list[torch.Tensor],
    iterations: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    amp: bool = False,
    weights: torch.Tensor | None = None,
) -> float:
    """Train on uint8 `images` with their `boxes`.

    SGD with momentum, a linear warm-up then a cosine decay, batches drawn with replacement
    (uniformly, or with probabilities proportional to `weights`) and random horizontal flips.
    Returns the mean loss of the last tenth of the iterations.
    """
    use_amp = amp and device.type == "cuda"
    generator = torch.Generator().manual_seed(seed)
    model.to(device).train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=1e-4)
    warmup = max(1, min(100, iterations // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _learning_rate_factor(step, warmup, iterations)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    losses = []
    for _ in range(iterations):
        picked = draw_indices(generator, len(images), batch_size, weights)
        batch_images, batch_boxes = [], []
        for index in picked:
            image, box = images[index], boxes[index]
            if torch.rand((), generator=generator) < 0.5:
                image, box = flip_horizontally(image, box)
            batch_images.append(image.to(device).float() / 255)
            batch_boxes.append(box)
        targets = [
            {key: value.to(device) for key, value in target.items()}
            for target in make_targets(batch_boxes)
        ]
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = sum(model(batch_images, targets).values())
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(loss.detach())

    tail = max(1, iterations // 10)
    return torch.stack(losses[-tail:]).mean().item()


@torch.no_grad()
def detect(
    model: FasterRCNN, images: list[torch.Tensor], batch_size: int, device: torch.device
) -> Detections:
    """Detections of the model on uint8 (C, H, W) images, moved back to the CPU."""
    model.to(device).eval()
    results: Detections = []
    for start in range(0, len(images), batch_size):
        batch = [image.to(device).float() / 255 for image in images[start : start + batch_size]]
        results.extend({key: value.cpu() for key, value in out.items()} for out in model(batch))
    return results

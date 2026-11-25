"""Synthetic thermal images for the detection study: the data the translators train on,
a grayscale shortcut, and batched translation of RGB images.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from thermal_flow.experiments.study import Predictor

# ITU-R BT.601 luma weights for red, green and blue.
_LUMA = (0.299, 0.587, 0.114)


class CropPairs(Dataset):
    """uint8 RGB/thermal pairs served as floats in [0, 1]. With a crop, each item is the same
    random window of both images, so a convolutional translator trains on smaller inputs and
    still runs on the full image.
    """

    def __init__(self, rgb: torch.Tensor, thermal: torch.Tensor, crop: int | None = None) -> None:
        if rgb.shape != thermal.shape:
            raise ValueError(f"rgb {tuple(rgb.shape)} and thermal {tuple(thermal.shape)} differ")
        self.rgb = rgb
        self.thermal = thermal
        self.crop = crop

    def __len__(self) -> int:
        return len(self.rgb)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rgb, thermal = self.rgb[index], self.thermal[index]
        if self.crop is not None and self.crop < rgb.shape[-1]:
            top = int(torch.randint(0, rgb.shape[-2] - self.crop + 1, ()))
            left = int(torch.randint(0, rgb.shape[-1] - self.crop + 1, ()))
            window = (slice(None), slice(top, top + self.crop), slice(left, left + self.crop))
            rgb, thermal = rgb[window], thermal[window]
        return {"rgb": rgb.float() / 255, "thermal": thermal.float() / 255}


def luminance(rgb: torch.Tensor) -> torch.Tensor:
    """Grayscale copy of uint8 (N, 3, H, W) images, repeated on three channels: the cheapest
    way to make a visible image look like a thermal one.
    """
    weights = torch.tensor(_LUMA).view(1, 3, 1, 1)
    gray = (rgb.float() * weights).sum(dim=1, keepdim=True)
    return gray.round().clamp(0, 255).byte().expand(-1, 3, -1, -1).contiguous()


@torch.no_grad()
def translate(predict: Predictor, rgb: torch.Tensor, batch_size: int, device) -> torch.Tensor:
    """Run a translator over uint8 RGB images and return the thermal images as uint8."""
    batches = []
    for start in range(0, len(rgb), batch_size):
        batch = rgb[start : start + batch_size].to(device).float() / 255
        batches.append((predict(batch).clamp(0, 1) * 255).round().byte().cpu())
    return torch.cat(batches)

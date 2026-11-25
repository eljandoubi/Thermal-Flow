"""Image pairs with their pedestrian boxes, held in memory for the detection study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from thermal_flow.datasets.annotations import read_boxes, scale_boxes
from thermal_flow.datasets.common import PairedRGBThermalDataset, _load_image


def evenly_spaced(total: int, limit: int | None) -> list[int]:
    """Indices of `limit` pairs spread over `total`, because neighbouring files are
    consecutive video frames. Without a limit (or with one above `total`), all indices.
    """
    if limit is None or limit >= total:
        return list(range(total))
    return torch.linspace(0, total - 1, limit).round().long().tolist()


def _resize_uint8(image: torch.Tensor, size: int) -> torch.Tensor:
    """Resize a (C, H, W) uint8 image to (C, size, size). The filter is antialiased because
    the sources are several times larger than the target.
    """
    resized = F.interpolate(
        image.float().unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return resized.squeeze(0).round().clamp(0, 255).byte()


@dataclass
class BoxedPairs:
    """Resized RGB and thermal images as uint8 tensors, with the pedestrian boxes of each
    pair in pixels of the resized image.
    """

    rgb: torch.Tensor
    thermal: torch.Tensor
    boxes: list[torch.Tensor]
    names: list[str]

    def __len__(self) -> int:
        return len(self.names)

    def take(self, indices: list[int]) -> BoxedPairs:
        return BoxedPairs(
            self.rgb[indices],
            self.thermal[indices],
            [self.boxes[i] for i in indices],
            [self.names[i] for i in indices],
        )

    @classmethod
    def from_folder(
        cls, root: str | Path, split: str, image_size: int, limit: int | None = None
    ) -> BoxedPairs:
        """Load a split of the paired layout, with `<split>/annotations/<name>.xml` next to the
        images. With a limit, the pairs are evenly spaced over the split.
        """
        dataset = PairedRGBThermalDataset(root, split, image_size=image_size)
        rgb, thermal, boxes, names = [], [], [], []
        for index in evenly_spaced(len(dataset), limit):
            rgb_path, thermal_path = dataset.pairs[index]
            annotation = dataset.split_dir / "annotations" / f"{rgb_path.stem}.xml"
            if not annotation.is_file():
                raise FileNotFoundError(
                    f"{annotation} does not exist. Convert LLVIP with `thermal-flow-data "
                    "convert-llvip`, which copies the annotations next to the images."
                )
            raw_boxes, source_size = read_boxes(annotation)
            rgb.append(_resize_uint8(_load_image(rgb_path, dataset.rgb_channels), image_size))
            thermal.append(
                _resize_uint8(_load_image(thermal_path, dataset.thermal_channels), image_size)
            )
            boxes.append(scale_boxes(raw_boxes, source_size, image_size))
            names.append(rgb_path.stem)
        return cls(torch.stack(rgb), torch.stack(thermal), boxes, names)

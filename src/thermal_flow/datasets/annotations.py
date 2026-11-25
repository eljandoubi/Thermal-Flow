"""Pedestrian boxes of LLVIP: one Pascal VOC XML file per image pair."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import torch


def _number(node: ET.Element, tag: str, path: str | Path) -> float:
    text = node.findtext(tag)
    if text is None:
        raise ValueError(f"{path}: no <{tag}> element")
    return float(text)


def read_boxes(path: str | Path) -> tuple[torch.Tensor, tuple[int, int]]:
    """Read one VOC file.

    Returns the boxes as an (n, 4) float tensor of (xmin, ymin, xmax, ymax) in pixels of
    the original image, and the (width, height) of that image.
    """
    text = Path(path).read_text()
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError(f"{path}: a DTD is not expected in an annotation file")
    root = ET.fromstring(text)
    size = root.find("size")
    if size is None:
        raise ValueError(f"{path}: no <size> element")
    width, height = int(_number(size, "width", path)), int(_number(size, "height", path))

    rows = []
    for node in root.iter("object"):
        box = node.find("bndbox")
        if box is None:
            raise ValueError(f"{path}: an <object> has no <bndbox>")
        rows.append([_number(box, tag, path) for tag in ("xmin", "ymin", "xmax", "ymax")])
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4), (width, height)


def scale_boxes(
    boxes: torch.Tensor, source: tuple[int, int], size: int, min_side: float = 1.0
) -> torch.Tensor:
    """Map boxes from an image of `source` (width, height) to its `size` x `size` resize.

    Boxes are clipped to the image. Boxes thinner than `min_side` pixels afterwards are
    dropped, because the detection losses reject empty boxes.
    """
    width, height = source
    factor = boxes.new_tensor([size / width, size / height, size / width, size / height])
    scaled = (boxes * factor).clamp(min=0, max=size)
    keep = ((scaled[:, 2] - scaled[:, 0]) >= min_side) & ((scaled[:, 3] - scaled[:, 1]) >= min_side)
    return scaled[keep]

from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

SplitMaker = Callable[..., None]

_VOC = """<annotation>
  <filename>{name}.png</filename>
  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>
{objects}
</annotation>
"""
_OBJECT = (
    "  <object><name>person</name><bndbox><xmin>{}</xmin><ymin>{}</ymin>"
    "<xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"
)


@pytest.fixture
def make_llvip_split() -> SplitMaker:
    """Write `count` pairs of an LLVIP-like split: dark visible images, thermal images with a
    bright rectangle per pedestrian, and one VOC file per pair with the same boxes.
    """

    def make(root: Path, split: str, count: int, size: tuple[int, int] = (64, 48)) -> None:
        width, height = size
        for kind in ("rgb", "thermal", "annotations"):
            (root / split / kind).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            boxes = [(8 + i, 10, 16 + i, 30)]
            if i % 2 == 0:
                boxes.append((40, 5, 48, 25))
            rgb = Image.new("RGB", size, color=(5 + i, 10, 15))
            thermal = Image.new("RGB", size, color=(20, 20, 20))
            draw = ImageDraw.Draw(thermal)
            for box in boxes:
                draw.rectangle(box, fill=(230, 230, 230))
            name = f"{i:06d}"
            rgb.save(root / split / "rgb" / f"{name}.png")
            thermal.save(root / split / "thermal" / f"{name}.png")
            objects = "\n".join(_OBJECT.format(*box) for box in boxes)
            (root / split / "annotations" / f"{name}.xml").write_text(
                _VOC.format(name=name, width=width, height=height, objects=objects)
            )

    return make


@pytest.fixture
def llvip_root(tmp_path: Path, make_llvip_split: SplitMaker) -> Path:
    root = tmp_path / "llvip"
    make_llvip_split(root, "train", 12)
    make_llvip_split(root, "test", 6)
    return root

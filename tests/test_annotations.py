from pathlib import Path

import pytest
import torch

from thermal_flow.datasets.annotations import read_boxes, scale_boxes

VOC = """<annotation>
  <filename>010001.jpg</filename>
  <size><width>1280</width><height>1024</height><depth>3</depth></size>
  <object>
    <name>person</name>
    <bndbox><xmin>100</xmin><ymin>200</ymin><xmax>140</xmax><ymax>300</ymax></bndbox>
  </object>
  <object>
    <name>person</name>
    <bndbox><xmin>640.5</xmin><ymin>512</ymin><xmax>680</xmax><ymax>600</ymax></bndbox>
  </object>
</annotation>
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "annotation.xml"
    path.write_text(text)
    return path


def test_read_boxes_returns_the_boxes_and_the_image_size(tmp_path: Path):
    boxes, size = read_boxes(_write(tmp_path, VOC))

    assert size == (1280, 1024)
    assert boxes.dtype == torch.float32
    assert boxes.tolist() == [[100.0, 200.0, 140.0, 300.0], [640.5, 512.0, 680.0, 600.0]]


def test_read_boxes_of_an_image_without_people_is_empty(tmp_path: Path):
    text = "<annotation><size><width>8</width><height>4</height></size></annotation>"

    boxes, size = read_boxes(_write(tmp_path, text))

    assert boxes.shape == (0, 4)
    assert size == (8, 4)


def test_read_boxes_rejects_a_dtd(tmp_path: Path):
    text = '<!DOCTYPE a [<!ENTITY x "y">]><annotation><size/></annotation>'

    with pytest.raises(ValueError, match="DTD"):
        read_boxes(_write(tmp_path, text))


@pytest.mark.parametrize(
    "text, message",
    [
        ("<annotation></annotation>", "no <size>"),
        ("<annotation><size><width>8</width></size></annotation>", "no <height>"),
        (
            "<annotation><size><width>8</width><height>4</height></size>"
            "<object><name>person</name></object></annotation>",
            "no <bndbox>",
        ),
        (
            "<annotation><size><width>8</width><height>4</height></size>"
            "<object><bndbox><xmin>1</xmin></bndbox></object></annotation>",
            "no <ymin>",
        ),
    ],
)
def test_read_boxes_names_what_is_missing(tmp_path: Path, text: str, message: str):
    with pytest.raises(ValueError, match=message):
        read_boxes(_write(tmp_path, text))


def test_scale_boxes_uses_one_factor_per_axis():
    boxes = torch.tensor([[100.0, 200.0, 140.0, 300.0]])

    scaled = scale_boxes(boxes, (1280, 1024), 256)

    assert torch.allclose(scaled, torch.tensor([[20.0, 50.0, 28.0, 75.0]]))


def test_scale_boxes_clips_to_the_image():
    boxes = torch.tensor([[-10.0, -5.0, 1290.0, 1030.0]])

    scaled = scale_boxes(boxes, (1280, 1024), 256)

    assert scaled.tolist() == [[0.0, 0.0, 256.0, 256.0]]


def test_scale_boxes_drops_boxes_thinner_than_a_pixel():
    boxes = torch.tensor([[0.0, 0.0, 2.0, 100.0], [0.0, 0.0, 40.0, 100.0], [0.0, 0.0, 40.0, 2.0]])

    scaled = scale_boxes(boxes, (1280, 1024), 256)

    assert scaled.tolist() == [[0.0, 0.0, 8.0, 25.0]]


def test_scale_boxes_keeps_an_empty_set_empty():
    assert scale_boxes(torch.zeros(0, 4), (10, 10), 5).shape == (0, 4)

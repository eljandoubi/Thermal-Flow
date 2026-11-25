from pathlib import Path

import pytest
import torch

from thermal_flow.datasets.boxed import BoxedPairs, evenly_spaced


def test_evenly_spaced_spreads_the_indices():
    assert evenly_spaced(10, 4) == [0, 3, 6, 9]


@pytest.mark.parametrize("limit", [None, 3, 10])
def test_evenly_spaced_keeps_everything_without_a_useful_limit(limit):
    assert evenly_spaced(3, limit) == [0, 1, 2]


def test_from_folder_loads_resized_uint8_pairs(llvip_root: Path):
    data = BoxedPairs.from_folder(llvip_root, "train", image_size=32)

    assert len(data) == 12
    assert data.rgb.shape == (12, 3, 32, 32)
    assert data.thermal.shape == (12, 3, 32, 32)
    assert data.rgb.dtype == data.thermal.dtype == torch.uint8
    assert data.names[:2] == ["000000", "000001"]


def test_from_folder_scales_the_boxes_to_the_resized_image(llvip_root: Path):
    data = BoxedPairs.from_folder(llvip_root, "train", image_size=32)

    # Images are 64 x 48: x is halved and y is multiplied by 32 / 48.
    assert torch.allclose(data.boxes[1], torch.tensor([[4.5, 10 * 32 / 48, 8.5, 20.0]]))
    assert data.boxes[0].shape == (2, 4)
    assert data.boxes[1].shape == (1, 4)


def test_boxes_cover_the_bright_pixels_of_the_thermal_image(llvip_root: Path):
    data = BoxedPairs.from_folder(llvip_root, "test", image_size=32)

    for thermal, boxes in zip(data.thermal, data.boxes, strict=True):
        inside = torch.zeros(32, 32, dtype=torch.bool)
        for xmin, ymin, xmax, ymax in boxes.round().long().tolist():
            inside[ymin:ymax, xmin:xmax] = True
        bright = thermal[0] > 128
        assert bright[inside].float().mean() > 0.6
        assert bright[~inside].float().mean() < 0.15


def test_from_folder_with_a_limit_spreads_the_pairs(llvip_root: Path):
    data = BoxedPairs.from_folder(llvip_root, "train", image_size=16, limit=4)

    assert data.names == ["000000", "000004", "000007", "000011"]


def test_take_keeps_images_boxes_and_names_aligned(llvip_root: Path):
    data = BoxedPairs.from_folder(llvip_root, "train", image_size=16)

    subset = data.take([5, 2])

    assert subset.names == ["000005", "000002"]
    assert torch.equal(subset.rgb[0], data.rgb[5])
    assert torch.equal(subset.thermal[1], data.thermal[2])
    assert subset.boxes[0] is data.boxes[5]
    assert len(subset) == 2


def test_from_folder_without_an_annotation_names_the_fix(llvip_root: Path):
    (llvip_root / "train" / "annotations" / "000003.xml").unlink()

    with pytest.raises(FileNotFoundError, match="convert-llvip"):
        BoxedPairs.from_folder(llvip_root, "train", image_size=16)

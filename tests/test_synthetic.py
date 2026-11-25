import pytest
import torch

from thermal_flow.experiments.synthetic import CropPairs, luminance, translate


def _numbered(count: int = 3, size: int = 8) -> torch.Tensor:
    """Images whose pixels are all different, so a crop shows where it was taken."""
    return torch.arange(count * 3 * size * size).remainder(251).byte().view(count, 3, size, size)


def test_crop_pairs_serve_floats_in_the_unit_range():
    rgb = _numbered()

    item = CropPairs(rgb, rgb.clone())[1]

    assert item["rgb"].dtype == torch.float32
    assert torch.allclose(item["rgb"], rgb[1].float() / 255)
    assert item["rgb"].max() <= 1


def test_crop_pairs_take_the_same_window_of_both_images():
    torch.manual_seed(0)
    rgb = _numbered()
    thermal = rgb + 1

    data = CropPairs(rgb, thermal, crop=4)
    for _ in range(20):
        item = data[2]
        assert item["rgb"].shape == (3, 4, 4)
        assert torch.allclose(item["thermal"], item["rgb"] + 1 / 255)


def test_crop_pairs_windows_stay_inside_the_image_and_vary():
    torch.manual_seed(0)
    rgb = _numbered(count=1)
    data = CropPairs(rgb, rgb.clone(), crop=4)

    windows = {tuple(data[0]["rgb"][0].flatten().tolist()) for _ in range(30)}

    assert len(windows) > 1
    for window in windows:
        assert len(window) == 16


@pytest.mark.parametrize("crop", [8, 16, None])
def test_crop_pairs_keep_the_whole_image_for_a_large_crop(crop):
    rgb = _numbered()

    item = CropPairs(rgb, rgb.clone(), crop=crop)[0]

    assert item["rgb"].shape == (3, 8, 8)


def test_crop_pairs_reject_mismatched_shapes():
    with pytest.raises(ValueError, match="differ"):
        CropPairs(torch.zeros(2, 3, 8, 8, dtype=torch.uint8), torch.zeros(2, 3, 4, 4).byte())


def test_luminance_weighs_the_channels_and_repeats_the_gray_level():
    rgb = torch.tensor([[[[255]], [[0]], [[0]]], [[[0]], [[255]], [[0]]]], dtype=torch.uint8)

    gray = luminance(rgb)

    assert gray.dtype == torch.uint8
    assert gray.shape == (2, 3, 1, 1)
    assert gray[0, :, 0, 0].tolist() == [76, 76, 76]
    assert gray[1, :, 0, 0].tolist() == [150, 150, 150]


def test_luminance_keeps_black_and_white():
    images = torch.stack([torch.zeros(3, 2, 2), torch.full((3, 2, 2), 255.0)]).byte()

    gray = luminance(images)

    assert gray[0].max() == 0
    assert gray[1].min() == 255


def test_translate_returns_uint8_images_in_order_across_batches():
    rgb = torch.stack([torch.full((3, 4, 4), 10 * i) for i in range(5)]).byte()

    out = translate(lambda batch: batch, rgb, batch_size=2, device=torch.device("cpu"))

    assert out.dtype == torch.uint8
    assert torch.equal(out, rgb)


def test_translate_clamps_to_the_valid_range():
    rgb = torch.full((2, 3, 2, 2), 200).byte()

    brighter = translate(lambda batch: batch * 2, rgb, 2, torch.device("cpu"))
    darker = translate(lambda batch: batch - 5, rgb, 2, torch.device("cpu"))

    assert brighter.min() == 255
    assert darker.max() == 0

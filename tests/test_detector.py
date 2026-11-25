import pytest
import torch

import thermal_flow.experiments.detector as detector_module
from thermal_flow.experiments.detector import (
    PERSON,
    _learning_rate_factor,
    build_detector,
    detect,
    draw_indices,
    flip_horizontally,
    make_targets,
    train_detector,
)

CPU = torch.device("cpu")


def _images(count: int = 4, size: int = 64) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Dark images with one bright square each, and the box of that square."""
    images = torch.full((count, 3, size, size), 20, dtype=torch.uint8)
    boxes = []
    for i in range(count):
        x = 8 + 4 * i
        images[i, :, 20:40, x : x + 12] = 230
        boxes.append(torch.tensor([[float(x), 20.0, float(x + 12), 40.0]]))
    return images, boxes


def test_make_targets_labels_every_box_as_a_person():
    targets = make_targets([torch.tensor([[1.0, 2.0, 5.0, 8.0], [0.0, 0.0, 3.0, 3.0]])])

    assert targets[0]["labels"].tolist() == [PERSON, PERSON]
    assert targets[0]["labels"].dtype == torch.int64
    assert targets[0]["boxes"].shape == (2, 4)


def test_make_targets_accepts_an_image_without_people():
    targets = make_targets([torch.zeros(0, 4)])

    assert targets[0]["boxes"].shape == (0, 4)
    assert targets[0]["labels"].shape == (0,)


def test_flip_mirrors_the_image_and_the_boxes():
    image = torch.arange(10, dtype=torch.uint8).repeat(3, 2, 1)
    boxes = torch.tensor([[2.0, 1.0, 5.0, 4.0]])

    flipped, flipped_boxes = flip_horizontally(image, boxes)

    assert flipped[0, 0].tolist() == list(range(9, -1, -1))
    assert flipped_boxes.tolist() == [[5.0, 1.0, 8.0, 4.0]]


def test_flipping_twice_gives_back_the_original():
    image = torch.randint(0, 255, (3, 6, 10), dtype=torch.uint8)
    boxes = torch.tensor([[2.0, 1.0, 5.0, 4.0], [0.0, 0.0, 10.0, 6.0]])

    again, again_boxes = flip_horizontally(*flip_horizontally(image, boxes))

    assert torch.equal(again, image)
    assert torch.equal(again_boxes, boxes)


def test_flipping_an_empty_set_of_boxes_keeps_the_shape():
    _, boxes = flip_horizontally(torch.zeros(3, 4, 4, dtype=torch.uint8), torch.zeros(0, 4))

    assert boxes.shape == (0, 4)


def test_draw_indices_without_weights_stays_in_range_and_repeats_with_the_seed():
    first = draw_indices(torch.Generator().manual_seed(3), 5, 50)
    second = draw_indices(torch.Generator().manual_seed(3), 5, 50)

    assert first == second
    assert set(first) <= set(range(5))
    assert len(set(first)) > 1


def test_draw_indices_follows_the_weights():
    weights = torch.tensor([0.9, 0.1, 0.0])

    picked = draw_indices(torch.Generator().manual_seed(0), 3, 4000, weights)

    assert 2 not in picked
    assert picked.count(0) / len(picked) == pytest.approx(0.9, abs=0.03)


def test_draw_indices_with_one_weight_always_picks_that_image():
    picked = draw_indices(torch.Generator().manual_seed(0), 3, 30, torch.tensor([0.0, 1.0, 0.0]))

    assert set(picked) == {1}


def test_draw_indices_rejects_weights_of_the_wrong_length():
    with pytest.raises(ValueError, match="2 weights for 3 images"):
        draw_indices(torch.Generator(), 3, 4, torch.tensor([0.5, 0.5]))


def test_learning_rate_warms_up_then_decays_to_zero():
    factors = [_learning_rate_factor(step, 10, 100) for step in range(100)]

    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == pytest.approx(1.0)
    assert factors[10] == pytest.approx(1.0)
    assert factors == sorted(factors[:10]) + sorted(factors[10:], reverse=True)
    assert factors[-1] < 0.01


def test_build_detector_has_one_foreground_class_and_the_requested_input_size():
    model = build_detector(96, pretrained_backbone=False)

    assert model.roi_heads.box_predictor.cls_score.out_features == 2
    assert model.transform.min_size == (96,)
    assert model.transform.max_size == 96


def test_training_moves_the_weights_and_returns_a_finite_loss():
    torch.manual_seed(0)
    model = build_detector(64, pretrained_backbone=False)
    before = model.rpn.head.cls_logits.weight.detach().clone()
    images, boxes = _images()

    loss = train_detector(model, images, boxes, 3, 2, 0.01, 0, CPU)

    assert 0 < loss < 100
    assert not torch.equal(model.rpn.head.cls_logits.weight, before)


def test_training_hands_its_weights_to_the_batch_sampler(monkeypatch):
    seen = []

    def fake_draw(generator, count, batch_size, weights=None):
        seen.append(weights)
        return list(range(batch_size))

    monkeypatch.setattr(detector_module, "draw_indices", fake_draw)
    model = build_detector(64, pretrained_backbone=False)
    images, boxes = _images()
    weights = torch.tensor([0.5, 0.25, 0.125, 0.125])

    train_detector(model, images, boxes, 2, 2, 0.01, 0, CPU, weights=weights)

    assert len(seen) == 2
    assert all(w is weights for w in seen)


def test_training_is_repeatable_with_the_same_seed():
    images, boxes = _images()
    losses = []
    for _ in range(2):
        torch.manual_seed(0)
        model = build_detector(64, pretrained_backbone=False)
        losses.append(train_detector(model, images, boxes, 3, 2, 0.01, 7, CPU))

    assert losses[0] == pytest.approx(losses[1])


def test_training_accepts_images_without_people():
    model = build_detector(64, pretrained_backbone=False)
    images, _ = _images(count=2)

    loss = train_detector(model, images, [torch.zeros(0, 4)] * 2, 2, 2, 0.01, 0, CPU)

    assert loss > 0


def test_detect_returns_cpu_detections_for_every_image_in_order():
    model = build_detector(64, pretrained_backbone=False)
    images, _ = _images(count=5)

    results = detect(model, list(images), batch_size=2, device=CPU)

    assert len(results) == 5
    for result in results:
        assert set(result) == {"boxes", "labels", "scores"}
        assert result["boxes"].device.type == "cpu"
        assert result["boxes"].shape[1] == 4
        assert len(result["boxes"]) == len(result["scores"]) == len(result["labels"])

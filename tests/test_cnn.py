import json
from pathlib import Path

import pytest
import torch

from imu_surface.training.cnn import ChannelNormalizer, ImuCNN, window_tensor
from imu_surface.training.config import load_config
from imu_surface.training.data import Example, Fold
from imu_surface.training.model import load_bundle, predict_samples
from imu_surface.training.runner import evaluate_fold


def window(offset):
    return tuple(tuple(float(offset + 10 * step + c) for c in range(10)) for step in range(128))


def test_cnn_tensor_layout_and_logits():
    values = window_tensor([window(0), window(100)])
    assert values.shape == (2, 10, 128)
    assert values.dtype == torch.float32
    assert values[1, 3, 5].item() == 153
    assert ImuCNN(classes=9, dropout=0.2)(values).shape == (2, 9)
    with pytest.raises(ValueError, match="128 × 10"):
        window_tensor([window(0)[1:]])


def test_normalization_is_per_channel_and_handles_constant_channels():
    train = window_tensor([window(0), window(10)])
    train[:, 0, :] = 3
    normalizer = ChannelNormalizer.fit(train)
    normalized = normalizer.transform(train)

    torch.testing.assert_close(normalized.mean(dim=(0, 2)), torch.zeros(10), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        normalized.std(dim=(0, 2), correction=0), torch.tensor([0.0] + [1.0] * 9)
    )
    shifted = normalizer.transform(train + 50)
    assert normalizer.scale[0, 0, 0] == 1
    assert torch.all(shifted[:, 0] == 50)


def test_grouped_fit_and_loaded_predictions(tmp_path):
    path = Path(__file__).resolve().parents[1] / "configs/training/ml-07.toml"
    content = path.read_bytes().replace(b"max_epochs = 30", b"max_epochs = 2")
    content = content.replace(b"repeats = 100", b"repeats = 2")
    config = load_config(path, content)
    classes = ("carpet", "concrete", "hard_tiles")
    train = tuple(
        Example(10 * group + index, group, label, window(group * 100 + index))
        for group in range(5)
        for index, label in enumerate(classes if group == 0 else classes[:2])
    )
    outer = (Example(50, 5, "carpet", window(10000)),)
    rows = []
    evaluate_fold(
        Fold("cv-test", train, outer), config, classes, tmp_path, {"inference_ns": []}, rows
    )

    model, restored_classes = load_bundle(tmp_path / "model")
    history = json.loads((tmp_path / "learning-curve.json").read_bytes())
    inner_train = set(history["train_groups"])
    inner_validation = set(history["validation_groups"])
    assert inner_train.isdisjoint(inner_validation)
    assert inner_train | inner_validation == set(range(5))
    assert 0 in inner_train
    expected = window_tensor([example.window for example in train if example.group in inner_train])
    torch.testing.assert_close(model.normalizer.mean, expected.mean(dim=(0, 2), keepdim=True))
    torch.testing.assert_close(
        model.normalizer.scale, expected.std(dim=(0, 2), correction=0, keepdim=True)
    )
    assert (
        history["best_epoch"]
        == min(history["epochs"], key=lambda epoch: epoch["validation_loss"])["epoch"]
    )
    assert restored_classes == classes
    [scores] = predict_samples(
        model, [reversed(list(enumerate(outer[0].window)))], restored_classes
    )
    assert tuple(scores) == classes
    assert sum(scores.values()) == pytest.approx(1.0)
    assert [row["series_id"] for row in rows] == [50]
    assert scores == pytest.approx({label: rows[0][f"p:{label}"] for label in classes})

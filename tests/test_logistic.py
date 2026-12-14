from pathlib import Path

import numpy as np
import pytest

from imu_surface.training.basic_features import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    extract_basic_features,
)
from imu_surface.training.config import load_config
from imu_surface.training.data import Example, Fold
from imu_surface.training.model import load_bundle, predict_samples
from imu_surface.training.runner import evaluate_fold

CHANNELS_V1 = (
    "orientation_X",
    "orientation_Y",
    "orientation_Z",
    "orientation_W",
    "angular_velocity_X",
    "angular_velocity_Y",
    "angular_velocity_Z",
    "linear_acceleration_X",
    "linear_acceleration_Y",
    "linear_acceleration_Z",
)


def constant_window(value):
    return ((value,) * 10,) * 128


def test_basic_statistics_and_column_order():
    assert FEATURE_VERSION == "imu-basic-stats-v1"
    assert FEATURE_NAMES == tuple(
        f"{channel}__{statistic}"
        for channel in CHANNELS_V1
        for statistic in ("mean", "std", "min", "max", "median", "range")
    )
    low = tuple(float(index * 10) for index in range(10))
    high = tuple(value + 8 for value in low)
    window = (low,) * 96 + (high,) * 32

    features = extract_basic_features([window, constant_window(123.0)])

    assert features.shape == (2, 60)
    assert features.dtype == np.float64
    expected = [[value + 2, np.sqrt(12), value, value + 8, value, 8] for value in low]
    np.testing.assert_allclose(features[0], np.ravel(expected))
    np.testing.assert_array_equal(features[1], [123, 0, 123, 123, 123, 0] * 10)


def test_basic_statistics_reject_an_extra_input_column():
    with pytest.raises(ValueError, match="requires canonical"):
        extract_basic_features([((0.0,) * 11,) * 128])


def test_pipeline_scaler_is_fitted_only_on_each_folds_training_windows(tmp_path):
    path = Path(__file__).resolve().parents[1] / "configs/training/ml-02.toml"
    config = load_config(path, path.read_bytes())
    classes = ("carpet", "concrete")
    first_group = (
        Example(10, 1, "carpet", constant_window(0.0)),
        Example(11, 1, "concrete", constant_window(2.0)),
    )
    second_group = (
        Example(20, 2, "carpet", constant_window(100.0)),
        Example(21, 2, "concrete", constant_window(106.0)),
    )

    for index, (train, validation, mean, variance) in enumerate(
        [(first_group, second_group, 1.0, 1.0), (second_group, first_group, 103.0, 9.0)]
    ):
        folder = tmp_path / f"cv-{index}"
        folder.mkdir()
        evidence = {"inference_ns": []}
        rows = []

        evaluate_fold(Fold(folder.name, train, validation), config, classes, folder, evidence, rows)

        restored, restored_classes = load_bundle(folder / "model")
        scaler = restored.pipeline.named_steps["scaler"]
        np.testing.assert_array_equal(scaler.mean_, [mean, 0, mean, mean, mean, 0] * 10)
        np.testing.assert_array_equal(
            scaler.var_, [variance, 0, variance, variance, variance, 0] * 10
        )
        assert scaler.n_samples_seen_ == len(train)
        assert [row["series_id"] for row in rows] == [example.series for example in validation]
        samples = [reversed(list(enumerate(example.window))) for example in validation]
        scores = predict_samples(restored, samples, restored_classes)
        for row, score in zip(rows, scores, strict=True):
            assert score == pytest.approx({label: row[f"p:{label}"] for label in classes})

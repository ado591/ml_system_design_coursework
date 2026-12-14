from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from imu_surface.training.basic_features import FEATURE_NAMES, extract_basic_features
from imu_surface.training.config import load_config
from imu_surface.training.data import Example, Fold
from imu_surface.training.model import load_bundle, predict_samples
from imu_surface.training.runner import evaluate_fold


def test_random_forest_uses_the_same_cv_and_fits_the_shared_features_on_train(tmp_path):
    directory = Path(__file__).resolve().parents[1] / "configs/training"
    rf_path = directory / "ml-03.toml"
    lr_path = directory / "ml-02.toml"
    config = load_config(rf_path, rf_path.read_bytes())
    baseline = load_config(lr_path, lr_path.read_bytes())
    assert config.data == baseline.data
    assert config.benchmark == baseline.benchmark

    classes = ("carpet", "concrete")

    def example(index, group, label, value):
        return Example(index, group, label, ((value,) * 10,) * 128)

    train = (example(1, 1, "carpet", 1.0), example(2, 1, "concrete", 5.0))
    validation = (example(3, 2, "carpet", 2.0), example(4, 2, "concrete", 10.0))
    fold = Fold("cv-test", train, validation)
    rows = []
    evidence = {"inference_ns": []}

    evaluate_fold(fold, config, classes, tmp_path, evidence, rows)

    model, vocabulary = load_bundle(tmp_path / "model")
    expected = RandomForestClassifier(random_state=42, **config.model.params)
    expected.fit(
        extract_basic_features([item.window for item in train]), [x.surface for x in train]
    )
    assert model.transform_version == "imu-basic-stats-v1"
    assert model.estimator.n_features_in_ == len(FEATURE_NAMES) == 60
    assert model.estimator.get_params() == expected.get_params()
    samples = [reversed(list(enumerate(item.window))) for item in validation]
    restored = predict_samples(model, samples, vocabulary)
    probabilities = expected.predict_proba(extract_basic_features([x.window for x in validation]))
    assert [row["series_id"] for row in rows] == [3, 4]
    for row, scores, reference in zip(rows, restored, probabilities, strict=True):
        assert scores == dict(zip(expected.classes_, reference, strict=True))
        assert scores == {label: row[f"p:{label}"] for label in classes}

    importance = evidence["feature_importance"]
    assert importance["method"] == "mean_decrease_in_impurity"
    assert tuple(importance["values"]) == FEATURE_NAMES
    np.testing.assert_array_equal(
        list(importance["values"].values()), expected.feature_importances_
    )

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from catboost import CatBoostClassifier

from imu_surface.training.config import load_config
from imu_surface.training.data import Example, Fold
from imu_surface.training.extended_features import ExtendedFeatures
from imu_surface.training.model import load_bundle, predict_samples
from imu_surface.training.runner import evaluate_fold


def test_catboost_uses_ml04_features_and_restores_fold_probabilities(tmp_path):
    directory = Path(__file__).resolve().parents[1] / "configs/training"
    path = directory / "ml-05.toml"
    baseline_path = directory / "ml-04-no-orientation.toml"
    config = load_config(path, path.read_bytes())
    baseline = load_config(baseline_path, baseline_path.read_bytes())
    assert config.data == baseline.data
    assert config.benchmark == baseline.benchmark
    assert config.experiment.seed == baseline.experiment.seed
    for key in ("feature_groups", "absolute_orientation"):
        assert config.model.params[key] == baseline.model.params[key]

    def example(index, group, label, value):
        return Example(index, group, label, ((value,) * 10,) * 128)

    train = (example(1, 1, "carpet", 1.0), example(2, 1, "concrete", 5.0))
    validation = (example(3, 2, "carpet", 2.0), example(4, 2, "wood", 10.0))
    classes = ("carpet", "concrete", "wood")
    fold = Fold("cv-test", train, validation)
    rows = []
    evidence = {"inference_ns": []}
    evaluate_fold(fold, config, classes, tmp_path, evidence, rows)

    model, vocabulary = load_bundle(tmp_path / "model")
    assert vocabulary == classes
    assert model.transform_version == "imu-extended-v1"
    assert model.predict_proba([]) == []
    features = ExtendedFeatures(
        baseline.model.params["feature_groups"], baseline.model.params["absolute_orientation"]
    )
    assert model.extract_features.names == features.names
    assert len(features.names) == 227

    params = config.model.params.copy()
    del params["feature_groups"], params["absolute_orientation"]
    reference = CatBoostClassifier(
        random_seed=config.experiment.seed, allow_writing_files=False, verbose=False, **params
    )
    reference.fit(features([item.window for item in train]), [item.surface for item in train])
    windows = [item.window for item in validation]
    probabilities = reference.predict_proba(features(windows), thread_count=1)
    restored = predict_samples(model, [reversed(list(enumerate(w))) for w in windows], vocabulary)
    assert [row["series_id"] for row in rows] == [3, 4]
    for row, scores, expected in zip(rows, restored, probabilities, strict=True):
        assert tuple(scores) == classes
        assert scores == {label: row[f"p:{label}"] for label in classes}
        assert scores["wood"] == 0.0
        np.testing.assert_allclose([scores[label] for label in reference.classes_], expected)
    assert evidence["fit_feature_seconds"] > 0
    assert len(evidence["feature_ns"]) == len(evidence["inference_ns"]) == 100
    assert evidence["model_bytes"] > 0


def test_catboost_early_stopping_uses_only_fixed_validation(tmp_path):
    path = Path(__file__).resolve().parents[1] / "configs/training/ml-05.toml"
    baseline = load_config(path, path.read_bytes())
    # Reverse the classes on the validation group so more trees worsen MultiClass.
    train = (
        Example(1, 10, "carpet", ((1.0,) * 10,) * 128),
        Example(2, 10, "wood", ((5.0,) * 10,) * 128),
    )
    validation = (
        Example(3, 20, "wood", train[0].window),
        Example(4, 20, "carpet", train[1].window),
    )
    fold = Fold("fixed-validation", train, validation)
    model = replace(
        baseline.model,
        params=baseline.model.params | {"iterations": 20, "early_stopping_rounds": 2},
    )
    config = replace(baseline, model=model)
    with pytest.raises(ValueError, match="only supported on fixed tuning validation"):
        evaluate_fold(fold, config, ("carpet", "wood"), tmp_path, {"inference_ns": []}, [])

    fixed = replace(config, data=replace(config.data, cv=None, cv_sha256=None))
    evidence = {"inference_ns": []}
    evaluate_fold(fold, fixed, ("carpet", "wood"), tmp_path, evidence, [])
    assert evidence["tree_count"] == 1

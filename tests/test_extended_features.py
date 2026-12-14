from pathlib import Path

import numpy as np
import pytest

from imu_surface.training.basic_features import extract_basic_features
from imu_surface.training.config import load_config
from imu_surface.training.extended_features import GROUP_NAMES, ExtendedFeatures
from imu_surface.training.model import load_bundle, new_classifier, predict_samples, save_bundle


def window():
    result = np.zeros((128, 10))
    result[:, 3] = 1
    return result


def feature_dict(groups, values, *, absolute_orientation=True):
    extractor = ExtendedFeatures(groups, absolute_orientation)
    return dict(zip(extractor.names, extractor([values])[0], strict=True))


def test_feature_groups_have_stable_columns_and_preserve_baseline():
    values = window()
    values[:, 4:] = np.random.default_rng(42).normal(size=(128, 6))
    full = ExtendedFeatures(tuple(GROUP_NAMES), True)
    row = full([values])[0]
    assert full([]).shape == (0, len(full.names))
    assert len(full.names) == len(set(full.names)) == 257
    np.testing.assert_array_equal(row[:60], extract_basic_features([values])[0])
    for group in GROUP_NAMES:
        alone = feature_dict([group], values)
        assert all(alone[name] == row[full.names.index(name)] for name in alone)


def test_frequency_and_temporal_features_on_known_signals():
    values = window()
    # Nyquist component has unit energy per sample and no negative-frequency partner.
    values[:, 4] = (-1.0) ** np.arange(128)
    phase = 2 * np.pi * np.arange(128) / 16
    values[:, 5] = 2 * np.sin(phase) + np.cos(3 * phase)
    features = feature_dict(["frequency", "temporal", "energy", "correlation"], values)
    assert features["frequency__angular_velocity_X__spectral_energy"] == pytest.approx(128)
    assert features["frequency__angular_velocity_X__band_4_fraction"] == pytest.approx(1)
    assert features["frequency__angular_velocity_X__dominant_1_cycles_per_sample"] == 0.5
    assert features["frequency__angular_velocity_Y__dominant_1_cycles_per_sample"] == 1 / 16
    assert features["frequency__angular_velocity_Y__dominant_2_cycles_per_sample"] == 3 / 16
    assert features["frequency__angular_velocity_Y__band_2_fraction"] == pytest.approx(0.8)
    assert features["temporal__angular_velocity_X__autocorr_lag_1"] == -127 / 128
    assert features["temporal__angular_velocity_X__centered_zcr"] == 1
    assert features["energy__angular_velocity_X__rms"] == 1
    assert features["energy__angular_velocity_X__energy"] == 128


def test_constant_channels_and_linear_dynamics():
    values = window()
    values[:, 4:7] = [3, 4, 0]
    values[:, 7] = np.arange(128)
    values[:, 8] = -2 * values[:, 7]
    features = feature_dict(tuple(GROUP_NAMES), values)
    assert all(np.isfinite(list(features.values())))
    assert features["physical__angular_velocity_norm__mean"] == 5
    assert features["statistics__angular_velocity_X__skewness"] == 0
    assert features["statistics__angular_velocity_X__excess_kurtosis"] == 0
    assert features["statistics__linear_acceleration_X__iqr"] == 63.5
    assert features["frequency__angular_velocity_X__spectral_energy"] == 0
    assert features["frequency__angular_velocity_X__dominant_1_cycles_per_sample"] == 0
    assert features["temporal__angular_velocity_X__autocorr_lag_1"] == 0
    assert features["temporal__angular_velocity_X__centered_zcr"] == 0
    assert features["dynamics__linear_acceleration_X__delta_abs_mean"] == 1
    assert features["dynamics__linear_acceleration_Y__delta_mean"] == -2
    assert features["correlation__angular_velocity_X__linear_acceleration_X"] == 0
    assert features["correlation__linear_acceleration_X__linear_acceleration_Y"] == pytest.approx(
        -1
    )
    assert features["orientation_change__path_angle_rad"] == 0


def test_relative_quaternions_are_invariant_to_sign_scale_and_fixed_frame_rotation():
    theta = np.linspace(0, np.pi, 128)
    values = window()
    rotated = window()
    values[:, 2], values[:, 3] = np.sin(theta / 2), np.cos(theta / 2)
    rotated[:, 2], rotated[:, 3] = np.sin((theta + 1.3) / 2), np.cos((theta + 1.3) / 2)
    rotated[:, :4] *= (np.linspace(0.1, 3, 128) * (-1.0) ** np.arange(128))[:, None]
    extractor = ExtendedFeatures(tuple(GROUP_NAMES), False)
    first, second = extractor([values, rotated])
    assert len(first) == 233
    assert not any(name.startswith("orientation_") for name in extractor.basic_names)
    np.testing.assert_allclose(first, second, atol=1e-14)
    assert first[extractor.names.index("orientation_change__path_angle_rad")] == pytest.approx(
        np.pi
    )
    assert first[extractor.names.index("orientation_change__end_angle_rad")] == pytest.approx(np.pi)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_are_rejected(bad_value):
    values = window()
    values[0, 4] = bad_value
    with pytest.raises(ValueError, match="finite sensor values"):
        ExtendedFeatures(tuple(GROUP_NAMES), True)([values])


def test_invalid_quaternion_and_numeric_overflow_are_rejected():
    values = window()
    values[0, :4] = 0
    with pytest.raises(ValueError, match="nonzero quaternions"):
        ExtendedFeatures(["orientation_change"], True)([values])
    values[0, 4] = 1e100
    with pytest.raises(ValueError, match="Random Forest numeric range"):
        ExtendedFeatures(["energy"], True)([values])
    values[0, 4] = 1e300
    with pytest.raises(ValueError, match="overflow feature extraction"):
        ExtendedFeatures(["energy"], True)([values])


def test_experiment_configs_reuse_ml03_and_cover_all_group_ablations(tmp_path):
    directory = Path(__file__).resolve().parents[1] / "configs/training"
    baseline_path = directory / "ml-03.toml"
    baseline = load_config(baseline_path, baseline_path.read_bytes())
    variants = {}
    for path in directory.glob("ml-04-*.toml"):
        config = load_config(path, path.read_bytes())
        assert config.data == baseline.data
        assert config.benchmark == baseline.benchmark
        assert config.experiment.seed == baseline.experiment.seed
        assert config.model.factory == baseline.model.factory
        model = new_classifier(config.model, config.experiment.seed)
        assert (
            model.estimator.get_params()
            == new_classifier(baseline.model, baseline.experiment.seed).estimator.get_params()
        )
        variants[path.stem.removeprefix("ml-04-")] = set(
            config.model.params.get("feature_groups", ())
        )

    assert len(variants) == 15
    assert not variants["control"]
    assert variants["full"] == variants["no-absolute-orientation"] == set(GROUP_NAMES)
    assert variants["no-orientation"] == set(GROUP_NAMES) - {"orientation_change"}
    for group in GROUP_NAMES:
        assert variants["without-" + group.replace("_", "-")] == set(GROUP_NAMES) - {group}

    path = directory / "ml-04-no-absolute-orientation.toml"
    config = load_config(path, path.read_bytes())
    model = new_classifier(config.model, config.experiment.seed)
    first, second = window(), window()
    second[:, 4] = 1
    values = [first, second]
    classes = ("carpet", "concrete")
    model.fit(values, classes)
    assert len(model.feature_importance()["values"]) == 233
    save_bundle(tmp_path / "model", model, config.model, config.experiment.seed, classes)
    restored, vocabulary = load_bundle(tmp_path / "model")
    assert restored.transform_version == "imu-extended-v1"
    assert predict_samples(
        restored, [reversed(list(enumerate(v))) for v in values], vocabulary
    ) == (model.predict_proba(values))

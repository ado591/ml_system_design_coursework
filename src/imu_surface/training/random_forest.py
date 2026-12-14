"""Random Forest on versioned basic or extended IMU features."""

import pickle
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter_ns

from sklearn.ensemble import RandomForestClassifier

from imu_surface.training.basic_features import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    extract_basic_features,
)
from imu_surface.training.extended_features import FEATURE_VERSION as EXTENDED_VERSION
from imu_surface.training.extended_features import ExtendedFeatures
from imu_surface.training.model import Scores
from imu_surface.training.windows import Window


class RandomForestAdapter:
    device = "cpu"
    transform_version = FEATURE_VERSION

    def __init__(self, *, seed: int, feature_groups=(), absolute_orientation=True, **params):
        features = ExtendedFeatures(feature_groups, absolute_orientation)
        if features.groups or not absolute_orientation:
            self.extract_features = features
            self.feature_names = features.names
            self.transform_version = EXTENDED_VERSION
        else:
            self.extract_features = extract_basic_features
            self.feature_names = FEATURE_NAMES
        self.estimator = RandomForestClassifier(random_state=seed, **params)

    def fit(self, windows: Sequence[Window], labels: Sequence[str]) -> None:
        start = perf_counter_ns()
        try:
            features = self.extract_features(windows)
        finally:
            self.fit_feature_seconds = (perf_counter_ns() - start) / 1e9
        self.estimator.fit(features, labels)

    def predict_proba(self, windows: Sequence[Window]) -> Sequence[Scores]:
        if len(windows) == 0:
            return []
        probabilities = self.estimator.predict_proba(self.extract_features(windows))
        classes = self.estimator.classes_.tolist()
        return [dict(zip(classes, row.tolist(), strict=True)) for row in probabilities]

    def feature_importance(self) -> dict:
        return {
            "method": "mean_decrease_in_impurity",
            "values": dict(
                zip(self.feature_names, self.estimator.feature_importances_.tolist(), strict=True)
            ),
        }

    def save(self, payload: Path) -> None:
        with payload.open("wb") as handle:
            pickle.dump(self.estimator, handle, protocol=5)

    def load(self, payload: Path) -> None:
        # The bundle caller is responsible for trusting the artifact's provenance.
        with payload.open("rb") as handle:
            self.estimator = pickle.load(handle)


def make_model(*, seed: int, **params) -> RandomForestAdapter:
    return RandomForestAdapter(seed=seed, **params)

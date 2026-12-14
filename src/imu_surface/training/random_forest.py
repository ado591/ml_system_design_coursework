"""Random Forest on the same window statistics as Logistic Regression."""

import pickle
from collections.abc import Sequence
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from imu_surface.training.basic_features import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    extract_basic_features,
)
from imu_surface.training.model import Scores
from imu_surface.training.windows import Window


class RandomForestAdapter:
    device = "cpu"
    transform_version = FEATURE_VERSION

    def __init__(self, *, seed: int, **params):
        self.estimator = RandomForestClassifier(random_state=seed, **params)

    def fit(self, windows: Sequence[Window], labels: Sequence[str]) -> None:
        self.estimator.fit(extract_basic_features(windows), labels)

    def predict_proba(self, windows: Sequence[Window]) -> Sequence[Scores]:
        if len(windows) == 0:
            return []
        probabilities = self.estimator.predict_proba(extract_basic_features(windows))
        classes = self.estimator.classes_.tolist()
        return [dict(zip(classes, row.tolist(), strict=True)) for row in probabilities]

    def feature_importance(self) -> dict:
        return {
            "method": "mean_decrease_in_impurity",
            "values": dict(
                zip(FEATURE_NAMES, self.estimator.feature_importances_.tolist(), strict=True)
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

"""Majority-class baseline with the shared window and bundle interface."""

import pickle
from collections.abc import Sequence
from pathlib import Path

from sklearn.dummy import DummyClassifier

from imu_surface.training.model import Scores
from imu_surface.training.windows import Window


class DummyAdapter:
    device = "cpu"
    transform_version = "no-features-v1"

    def __init__(self, *, seed: int, strategy: str):
        self.estimator = DummyClassifier(strategy=strategy, random_state=seed)

    def fit(self, windows: Sequence[Window], labels: Sequence[str]) -> None:
        # Keep one empty row per window. The estimator learns from labels alone.
        self.estimator.fit([()] * len(windows), labels)

    def predict_proba(self, windows: Sequence[Window]) -> Sequence[Scores]:
        probabilities = self.estimator.predict_proba([()] * len(windows))
        classes = self.estimator.classes_.tolist()
        return [dict(zip(classes, row.tolist(), strict=True)) for row in probabilities]

    def save(self, payload: Path) -> None:
        with payload.open("wb") as handle:
            pickle.dump(self.estimator, handle, protocol=5)

    def load(self, payload: Path) -> None:
        # The bundle interface requires the caller to validate provenance before loading.
        with payload.open("rb") as handle:
            self.estimator = pickle.load(handle)


def make_model(*, seed: int, strategy: str = "most_frequent") -> DummyAdapter:
    return DummyAdapter(seed=seed, strategy=strategy)

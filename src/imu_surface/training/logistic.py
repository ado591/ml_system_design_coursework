"""Logistic Regression with fold-local standardization."""

import pickle
from collections.abc import Sequence
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from imu_surface.training.basic_features import FEATURE_VERSION, extract_basic_features
from imu_surface.training.model import Scores
from imu_surface.training.windows import Window


class LogisticAdapter:
    device = "cpu"
    transform_version = FEATURE_VERSION

    def __init__(self, *, seed: int, C: float, max_iter: int, tol: float):
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs", C=C, max_iter=max_iter, tol=tol, random_state=seed
                    ),
                ),
            ]
        )

    def fit(self, windows: Sequence[Window], labels: Sequence[str]) -> None:
        self.pipeline.fit(extract_basic_features(windows), labels)

    def predict_proba(self, windows: Sequence[Window]) -> Sequence[Scores]:
        if len(windows) == 0:
            return []
        probabilities = self.pipeline.predict_proba(extract_basic_features(windows))
        classes = self.pipeline.classes_.tolist()
        return [dict(zip(classes, row.tolist(), strict=True)) for row in probabilities]

    def save(self, payload: Path) -> None:
        with payload.open("wb") as handle:
            pickle.dump(self.pipeline, handle, protocol=5)

    def load(self, payload: Path) -> None:
        # The bundle caller is responsible for trusting the artifact's provenance.
        with payload.open("rb") as handle:
            self.pipeline = pickle.load(handle)


def make_model(
    *, seed: int, C: float = 1.0, max_iter: int = 1000, tol: float = 1e-4
) -> LogisticAdapter:
    return LogisticAdapter(seed=seed, C=C, max_iter=max_iter, tol=tol)

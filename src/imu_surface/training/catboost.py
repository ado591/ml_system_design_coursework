"""CatBoost on the versioned extended IMU features."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter_ns

from catboost import CatBoostClassifier

from imu_surface.training.extended_features import FEATURE_VERSION, ExtendedFeatures
from imu_surface.training.model import Scores
from imu_surface.training.windows import Window


class CatBoostAdapter:
    device = "cpu"
    transform_version = FEATURE_VERSION

    def __init__(
        self,
        *,
        seed: int,
        feature_groups: Sequence[str],
        absolute_orientation: bool,
        thread_count: int = 1,
        early_stopping_rounds: int | None = None,
        **params,
    ):
        self.extract_features = ExtendedFeatures(feature_groups, absolute_orientation)
        self.thread_count = thread_count
        self.early_stopping_rounds = early_stopping_rounds
        self.estimator = CatBoostClassifier(
            random_seed=seed,
            task_type="CPU",
            thread_count=thread_count,
            allow_writing_files=False,
            verbose=False,
            **params,
        )

    def fit(
        self,
        windows: Sequence[Window],
        labels: Sequence[str],
        *,
        validation: tuple[Sequence[Window], Sequence[str]] | None = None,
    ) -> None:
        start = perf_counter_ns()
        try:
            features = self.extract_features(windows)
        finally:
            self.fit_feature_seconds = (perf_counter_ns() - start) / 1e9
        if validation is None:
            if self.early_stopping_rounds is not None:
                raise ValueError("CatBoost early stopping requires a tuning validation set")
            self.estimator.fit(features, labels)
        else:
            valid_windows, valid_labels = validation
            self.estimator.fit(
                features,
                labels,
                eval_set=(self.extract_features(valid_windows), valid_labels),
                use_best_model=True,
                early_stopping_rounds=self.early_stopping_rounds,
            )
        self.tree_count = self.estimator.tree_count_

    def predict_proba(self, windows: Sequence[Window]) -> Sequence[Scores]:
        if len(windows) == 0:
            return []
        probabilities = self.estimator.predict_proba(
            self.extract_features(windows), thread_count=self.thread_count
        )
        classes = self.estimator.classes_.tolist()
        return [dict(zip(classes, row.tolist(), strict=True)) for row in probabilities]

    def save(self, payload: Path) -> None:
        self.estimator.save_model(str(payload), format="cbm")

    def load(self, payload: Path) -> None:
        self.estimator.load_model(str(payload), format="cbm")


def make_model(*, seed: int, **params) -> CatBoostAdapter:
    return CatBoostAdapter(seed=seed, **params)

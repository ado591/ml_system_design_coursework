"""A dependency-free fixture adapter used only on synthetic data."""

import json
from collections import defaultdict
from math import exp
from pathlib import Path
from statistics import mean

from imu_surface.prepare_data import json_bytes

SMOKE_FACTORY = "imu_surface.training._smoke_model:make_model"


class FixtureClassifier:
    device = "cpu"
    transform_version = "synthetic-centered-channel-mean-v1"

    def __init__(self):
        self.center = 0.0
        self.prototypes = {}

    def fit(self, windows, labels):
        values = [mean(sample[0] for sample in window) for window in windows]
        self.center = mean(values)
        by_class = defaultdict(list)
        for value, label in zip(values, labels, strict=True):
            by_class[label].append(value - self.center)
        self.prototypes = {label: mean(items) for label, items in by_class.items()}

    def predict_proba(self, windows):
        output = []
        for window in windows:
            value = mean(sample[0] for sample in window) - self.center
            distances = {label: abs(value - center) for label, center in self.prototypes.items()}
            minimum = min(distances.values())
            scores = {label: exp(minimum - distance) for label, distance in distances.items()}
            total = sum(scores.values())
            output.append({label: score / total for label, score in scores.items()})
        return output

    def save(self, payload: Path):
        payload.write_bytes(json_bytes({"center": self.center, "prototypes": self.prototypes}))

    def load(self, payload: Path):
        state = json.loads(payload.read_bytes())
        self.center = state["center"]
        self.prototypes = state["prototypes"]


def make_model(*, seed: int) -> FixtureClassifier:
    return FixtureClassifier()

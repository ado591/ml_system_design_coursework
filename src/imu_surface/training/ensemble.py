"""Fixed equal-weight voting and loading of paired, fitted model bundles."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from imu_surface.prepare_data import file_sha256
from imu_surface.training.model import Classifier, Scores, load_bundle, predict
from imu_surface.training.windows import Window

VERSION = "soft-voting-v1"
FACTORIES = {
    "catboost": "imu_surface.training.catboost:make_model",
    "cnn": "imu_surface.training.cnn:make_model",
}
WEIGHTS = dict.fromkeys(FACTORIES, 0.5)


def blend(catboost: Scores, cnn: Scores, classes: tuple[str, ...]) -> dict[str, float]:
    return {label: (catboost[label] + cnn[label]) * 0.5 for label in classes}


@dataclass(frozen=True)
class SoftVoting:
    catboost: Classifier
    cnn: Classifier
    classes: tuple[str, ...]

    def predict_proba(self, windows: Sequence[Window]) -> list[dict[str, float]]:
        catboost = predict(self.catboost, windows, self.classes)
        cnn = predict(self.cnn, windows, self.classes)
        return [
            blend(tabular, temporal, self.classes)
            for tabular, temporal in zip(catboost, cnn, strict=True)
        ]


def load_ensemble(path: Path) -> SoftVoting:
    """Load a trusted pair. Each branch retains its fitted preprocessing."""
    manifest = json.loads((path / "ensemble.json").read_bytes())
    classes = tuple(manifest["classes"])
    members = manifest["members"]
    if (
        manifest["version"] != VERSION
        or manifest["weights"] != WEIGHTS
        or set(members) != FACTORIES.keys()
        or not classes
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("invalid soft voting manifest")

    for name, factory in FACTORIES.items():
        bundle = path / name / "bundle.json"
        if file_sha256(bundle) != members[name]["bundle_sha256"]:
            raise ValueError(f"{name}: bundle hash differs from the ensemble manifest")
        metadata = json.loads(bundle.read_bytes())
        if metadata["factory"] != factory or tuple(metadata["classes"]) != classes:
            raise ValueError(f"{name}: incompatible factory or ordered class vocabulary")
    catboost, _ = load_bundle(path / "catboost")
    cnn, _ = load_bundle(path / "cnn")
    return SoftVoting(catboost, cnn, classes)

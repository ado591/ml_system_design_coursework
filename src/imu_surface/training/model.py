"""Adapter and artifact interface for classifiers with fold-local preprocessing."""

import json
from collections.abc import Mapping, Sequence
from importlib import import_module
from math import isclose, isfinite
from pathlib import Path
from typing import Protocol

from imu_surface.data_contract import SCHEMA_VERSION
from imu_surface.prepare_data import file_sha256, json_bytes
from imu_surface.training.config import ModelConfig
from imu_surface.training.windows import Samples, Window, transform_window

BUNDLE_VERSION = "classifier-bundle-v1"
Scores = Mapping[str, float]


class Predictor(Protocol):
    def predict_proba(self, windows: Sequence[Window]) -> Sequence[Scores]: ...


class Classifier(Predictor, Protocol):
    """Owns the learned preprocessing and estimator. Prediction is synchronous."""

    device: str
    transform_version: str

    def fit(self, windows: Sequence[Window], labels: Sequence[str]) -> None: ...

    def save(self, payload: Path) -> None: ...

    def load(self, payload: Path) -> None: ...


def new_classifier(config: ModelConfig, seed: int) -> Classifier:
    module, name = config.factory.split(":")
    factory = getattr(import_module(module), name)
    return factory(seed=seed, **config.params)


def predict(model: Predictor, windows: Sequence[Window], classes: tuple[str, ...]):
    output = []
    vocabulary = set(classes)
    for row in model.predict_proba(windows):
        if row.keys() - vocabulary:
            raise ValueError("model returned an unknown class")
        scores = {label: float(row.get(label, 0.0)) for label in classes}
        if any(
            not isfinite(value) or not 0 <= value <= 1 for value in scores.values()
        ) or not isclose(sum(scores.values()), 1, abs_tol=1e-6):
            raise ValueError("invalid class probabilities")
        output.append(scores)
    if len(output) != len(windows):
        raise ValueError("model returned the wrong number of predictions")
    return output


def predict_samples(model: Predictor, windows: Sequence[Samples], classes: tuple[str, ...]):
    """Serving entry point for indexed sensor samples."""
    return predict(model, [transform_window(samples) for samples in windows], classes)


def save_bundle(
    path: Path, model: Classifier, config: ModelConfig, seed: int, classes: tuple[str, ...]
) -> int:
    path.mkdir()
    payload = path / "payload"
    model.save(payload)
    if not payload.is_file() or payload.is_symlink() or payload.stat().st_size == 0:
        raise ValueError("model adapter must write a non-empty payload file")
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "payload_sha256": file_sha256(payload),
        "transform_version": model.transform_version,
        "factory": config.factory,
        "params": config.params,
        "seed": seed,
        "classes": classes,
    }
    metadata = path / "bundle.json"
    metadata.write_bytes(json_bytes(manifest))
    return payload.stat().st_size + metadata.stat().st_size


def load_bundle(path: Path) -> tuple[Classifier, tuple[str, ...]]:
    """Load a trusted bundle. The caller must authorize the bundle's provenance."""
    metadata = json.loads((path / "bundle.json").read_bytes())
    payload = path / "payload"
    if (
        metadata["bundle_version"] != BUNDLE_VERSION
        or metadata["schema_version"] != SCHEMA_VERSION
        or metadata["payload_sha256"] != file_sha256(payload)
    ):
        raise ValueError("incompatible model bundle or payload integrity check failed")
    config = ModelConfig(metadata["factory"], metadata["params"])
    model = new_classifier(config, metadata["seed"])
    if model.transform_version != metadata["transform_version"]:
        raise ValueError("model transform version differs from the bundle")
    model.load(payload)
    return model, tuple(metadata["classes"])

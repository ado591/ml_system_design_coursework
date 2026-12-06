"""Versioned configuration for a development experiment."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from imu_surface.prepare_data import json_bytes

NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
DIGEST = re.compile(r"[a-f0-9]{64}")


def require_digest(value: str) -> None:
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise ValueError("expected a lowercase SHA-256 digest")


@dataclass(frozen=True)
class DataConfig:
    raw: Path
    split: Path
    split_sha256: str
    cv: Path | None = None
    cv_sha256: str | None = None

    def __post_init__(self):
        require_digest(self.split_sha256)
        if (self.cv is None) != (self.cv_sha256 is None):
            raise ValueError("cv and cv_sha256 must be specified together")
        if self.cv_sha256 is not None:
            require_digest(self.cv_sha256)


@dataclass(frozen=True)
class ModelConfig:
    factory: str
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        module, separator, name = self.factory.partition(":")
        if not (
            separator
            and name.isidentifier()
            and all(part.isidentifier() for part in module.split("."))
        ):
            raise ValueError("model.factory must be module:callable")
        if not isinstance(self.params, dict):
            raise ValueError("model.params must be a table")
        if "seed" in self.params:
            raise ValueError("set the seed in experiment.seed")
        json_bytes(self.params)


@dataclass(frozen=True)
class Benchmark:
    batch_size: int = 1
    warmup: int = 10
    repeats: int = 100

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Experiment:
    name: str
    task: str
    seed: int
    baseline: str

    def __post_init__(self):
        if not NAME.fullmatch(self.name) or not re.fullmatch(r"ML-\d\d", self.task):
            raise ValueError("expected a run name and an ML task ID")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if not isinstance(self.baseline, str) or not self.baseline.strip():
            raise ValueError("baseline must name the comparison or explain its absence")


@dataclass(frozen=True)
class Config:
    experiment: Experiment
    data: DataConfig
    model: ModelConfig
    benchmark: Benchmark


def load_config(path: Path, content: bytes) -> Config:
    raw = tomllib.loads(content.decode("utf-8"))
    version = raw.pop("version", None)
    if type(version) is not int or version != 1:
        raise ValueError("unsupported training configuration version")
    if raw.keys() - {"experiment", "data", "model", "benchmark"}:
        raise ValueError("unknown configuration table")
    data = raw["data"]
    for key in ("raw", "split", "cv"):
        if key in data:
            data[key] = (path.parent / data[key]).resolve()
    return Config(
        Experiment(**raw["experiment"]),
        DataConfig(**data),
        ModelConfig(**raw["model"]),
        Benchmark(**raw.get("benchmark", {})),
    )

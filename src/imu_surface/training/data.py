"""Load pinned development windows and grouped evaluation folds."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from imu_surface.data_contract import (
    CHANNELS,
    LABEL_COLUMNS,
    MEASUREMENT_COLUMNS,
    SCHEMA_VERSION,
    SURFACES,
    DataContractError,
)
from imu_surface.data_split import PARTITIONS, SPLIT_SEED, SPLIT_VERSION
from imu_surface.prepare_data import SOURCE_FILES, SOURCES, csv_rows, file_sha256, json_bytes
from imu_surface.prepare_data import nonnegative_integer as csv_integer
from imu_surface.training.config import NAME, DataConfig, require_digest
from imu_surface.training.windows import Window, transform_window

LABELS = "y_train.csv"
MEASUREMENTS = "X_train.csv"
CV_VERSION = "development-group-cv-v1"


@dataclass(frozen=True)
class Assignment:
    group: int
    partition: str


@dataclass(frozen=True)
class Example:
    series: int
    group: int
    surface: str
    window: Window


@dataclass(frozen=True)
class Fold:
    name: str
    train: tuple[Example, ...]
    validation: tuple[Example, ...]


@dataclass(frozen=True)
class Development:
    source: str
    classes: tuple[str, ...]
    folds: tuple[Fold, ...]
    lineage: dict


def pinned_json(path: Path, expected_digest: str) -> dict:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise DataContractError(f"{path.name}: SHA-256 does not match the pinned digest")
    value = json.loads(content)
    if not isinstance(value, dict):
        raise DataContractError(f"{path.name}: expected a JSON object")
    return value


def nonnegative_id(value: int) -> int:
    if type(value) is not int or value < 0:
        raise DataContractError("manifest IDs must be non-negative integers")
    return value


def assignments(manifest: dict) -> dict[int, Assignment]:
    by_series = {}
    groups = {}
    for entry in manifest["series"]:
        series = nonnegative_id(entry["series_id"])
        group = nonnegative_id(entry["group_id"])
        partition = entry["split"]
        if series in by_series or partition not in PARTITIONS:
            raise DataContractError("invalid or duplicate split assignment")
        if groups.setdefault(group, partition) != partition:
            raise DataContractError(f"group {group} crosses partitions")
        by_series[series] = Assignment(group, partition)
    if set(groups.values()) != set(PARTITIONS):
        raise DataContractError("expected non-empty train, validation and holdout partitions")
    return by_series


def read_examples(
    raw: Path, split: dict[int, Assignment], partitions: frozenset[str]
) -> tuple[Example, ...]:
    labels = {}
    seen = set()
    for _, row in csv_rows(raw / LABELS, LABEL_COLUMNS):
        series = csv_integer(row["series_id"], "series_id")
        if series not in split or series in seen:
            raise DataContractError(f"unknown or duplicate label series {series}")
        seen.add(series)
        assignment = split[series]
        if assignment.partition not in partitions:
            continue
        if csv_integer(row["group_id"], "group_id") != assignment.group:
            raise DataContractError(f"group differs from the split for series {series}")
        surface = row["surface"]
        if not surface or surface.strip() != surface:
            raise DataContractError(f"invalid label for series {series}")
        labels[series] = surface
    if seen != split.keys():
        raise DataContractError("label series differ from the split")

    samples = defaultdict(list)
    row_ids = set()
    for _, row in csv_rows(raw / MEASUREMENTS, MEASUREMENT_COLUMNS):
        series = csv_integer(row["series_id"], "series_id")
        if series not in split:
            raise DataContractError(f"unknown measurement series {series}")
        if series not in labels:
            continue
        row_id = row["row_id"]
        if not row_id.strip() or row_id in row_ids:
            raise DataContractError(f"invalid or duplicate measurement key for series {series}")
        row_ids.add(row_id)
        index = csv_integer(row["measurement_number"], "measurement_number")
        samples[series].append((index, tuple(row[channel] for channel in CHANNELS)))

    examples = []
    for series, surface in sorted(labels.items()):
        try:
            window = transform_window(samples.pop(series, ()))
        except DataContractError as error:
            raise DataContractError(f"series {series}: {error}") from error
        examples.append(Example(series, split[series].group, surface, window))
    return tuple(examples)


def verified_examples(
    raw: Path, split: dict[int, Assignment], hashes: dict, partitions: frozenset[str]
) -> tuple[Example, ...]:
    for name in (LABELS, MEASUREMENTS):
        if file_sha256(raw / name) != hashes[name]:
            raise DataContractError(f"{name}: SHA-256 differs from the split manifest")
    examples = read_examples(raw, split, partitions)
    for name in (LABELS, MEASUREMENTS):
        if file_sha256(raw / name) != hashes[name]:
            raise DataContractError(f"{name}: input changed during loading")
    return examples


def make_fold(name: str, examples: tuple[Example, ...], validation: set[int]) -> Fold:
    train = tuple(example for example in examples if example.group not in validation)
    valid = tuple(example for example in examples if example.group in validation)
    if not train or not valid:
        raise DataContractError(f"{name}: train and validation must be non-empty")
    return Fold(name, train, valid)


def cv_folds(config: DataConfig, examples: tuple[Example, ...], train_only: set[int]):
    document = pinned_json(config.cv, config.cv_sha256)
    if document["version"] != CV_VERSION or document["split_sha256"] != config.split_sha256:
        raise DataContractError("CV version or parent split digest differs")
    eligible = {example.group for example in examples} - train_only
    covered = set()
    names = set()
    folds = []
    for entry in document["folds"]:
        name = entry["name"]
        if not NAME.fullmatch(name) or name in names:
            raise DataContractError("invalid or duplicate CV fold name")
        names.add(name)
        groups = [nonnegative_id(value) for value in entry["validation_groups"]]
        group_set = set(groups)
        if len(groups) != len(group_set) or group_set & covered or group_set - eligible:
            raise DataContractError(f"{name}: duplicate or ineligible CV validation groups")
        covered.update(group_set)
        folds.append(make_fold(name, examples, group_set))
    if len(folds) < 2 or covered != eligible:
        raise DataContractError("CV must score every eligible development group exactly once")
    return tuple(folds)


def load_development(config: DataConfig) -> Development:
    manifest = pinned_json(config.split, config.split_sha256)
    source = manifest["source"]
    if (
        source not in SOURCES
        or manifest["schema_version"] != SCHEMA_VERSION
        or manifest["split_version"] != SPLIT_VERSION
        or manifest["seed"] != SPLIT_SEED
    ):
        raise DataContractError("unsupported data source, schema, split version or split seed")
    hashes = manifest["raw_sha256"]
    if set(hashes) != set(SOURCE_FILES):
        raise DataContractError("unexpected source files in manifest")
    for digest in hashes.values():
        require_digest(digest)
    if manifest["data_version"] != "sha256:" + hashlib.sha256(json_bytes(hashes)).hexdigest():
        raise DataContractError("data version differs from the manifest input hashes")

    split = assignments(manifest)
    examples = verified_examples(config.raw, split, hashes, frozenset({"train", "validation"}))

    classes = {example.surface for example in examples}
    train_only_classes = set(manifest["train_only_classes"])
    if (source == "career-con-2019" and classes != SURFACES) or train_only_classes - classes:
        raise DataContractError("unexpected development class vocabulary")
    train_only = {example.group for example in examples if example.surface in train_only_classes}
    validation = {item.group for item in split.values() if item.partition == "validation"}
    if validation & train_only:
        raise DataContractError("train-only group assigned to validation")
    if config.cv is None:
        folds = (make_fold("fixed-validation", examples, validation),)
    else:
        folds = cv_folds(config, examples, train_only)
    lineage = {key: value for key, value in manifest.items() if key != "series"}
    lineage.update(
        split_sha256=config.split_sha256,
        cv_sha256=config.cv_sha256,
        evaluation=CV_VERSION if config.cv else "fixed-validation",
        development_windows=len(examples),
        oof_windows=sum(len(fold.validation) for fold in folds),
    )
    return Development(source, tuple(sorted(classes)), folds, lineage)

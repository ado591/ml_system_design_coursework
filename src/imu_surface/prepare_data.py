"""Validate the CareerCon inputs and write a versioned split and audit bundle."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from imu_surface.data_contract import (
    CHANNELS,
    LABEL_COLUMNS,
    MEASUREMENT_COLUMNS,
    SCHEMA_VERSION,
    SUBMISSION_COLUMNS,
    SURFACES,
    WINDOW_SIZE,
    DataContractError,
    check_measurement_number,
    check_window_size,
    sensor_values,
)
from imu_surface.data_split import (
    CANDIDATES,
    PARTITIONS,
    SPLIT_SEED,
    SPLIT_VERSION,
    TARGET_FRACTIONS,
    Label,
    assign_groups,
)

SOURCE_FILES = ("X_train.csv", "y_train.csv", "X_test.csv", "sample_submission.csv")
SOURCES = ("career-con-2019", "synthetic")


def csv_rows(path: Path, columns: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if sorted(reader.fieldnames or []) != sorted(columns):
            raise DataContractError(f"{path.name}: expected columns {', '.join(columns)}")
        for row in reader:
            if None in row or None in row.values():
                raise DataContractError(f"{path.name}:{reader.line_num}: unexpected CSV row width")
            yield reader.line_num, row


def nonnegative_integer(value: str, column: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise DataContractError(f"{column}: expected a non-negative integer")
    return int(value)


def read_labels(path: Path, source: str) -> dict[int, Label]:
    labels: dict[int, Label] = {}
    for line, row in csv_rows(path, LABEL_COLUMNS):
        try:
            series_id = nonnegative_integer(row["series_id"], "series_id")
            group_id = nonnegative_integer(row["group_id"], "group_id")
            surface = row["surface"]
            if not surface or surface != surface.strip():
                raise DataContractError("surface: expected a non-empty label without padding")
            if series_id in labels:
                raise DataContractError(f"duplicate label for series_id {series_id}")
            labels[series_id] = Label(group_id, surface)
        except DataContractError as error:
            raise DataContractError(f"{path.name}:{line}: {error}") from error
    if not labels:
        raise DataContractError(f"{path.name}: no labels")
    observed = {label.surface for label in labels.values()}
    if source == "career-con-2019" and observed != SURFACES:
        raise DataContractError(
            f"{path.name}: unexpected class vocabulary "
            f"(missing={sorted(SURFACES - observed)}, unknown={sorted(observed - SURFACES)})"
        )
    return labels


def read_submission_ids(path: Path) -> set[int]:
    series_ids = set()
    for line, row in csv_rows(path, SUBMISSION_COLUMNS):
        try:
            series_id = nonnegative_integer(row["series_id"], "series_id")
            if series_id in series_ids:
                raise DataContractError(f"duplicate series_id {series_id}")
        except DataContractError as error:
            raise DataContractError(f"{path.name}:{line}: {error}") from error
        series_ids.add(series_id)
    if not series_ids:
        raise DataContractError(f"{path.name}: no submission series")
    return series_ids


@dataclass
class ChannelStats:
    minimum: float = float("inf")
    maximum: float = float("-inf")
    zeros: int = 0

    def observe(self, number: float) -> None:
        self.minimum = min(self.minimum, number)
        self.maximum = max(self.maximum, number)
        self.zeros += number == 0


def audit_measurements(path: Path, expected_ids: set[int] | None, reference_ids: set[int]) -> dict:
    by_series: dict[int, set[int]] = {}
    row_ids = set()
    last_index: dict[int, int] = {}
    order_breaks = 0
    reference_count = 0
    channel_stats = [ChannelStats() for _ in CHANNELS] if reference_ids else []

    for line, row in csv_rows(path, MEASUREMENT_COLUMNS):
        try:
            series_id = nonnegative_integer(row["series_id"], "series_id")
            index = nonnegative_integer(row["measurement_number"], "measurement_number")
            check_measurement_number(index)
            if expected_ids is not None and series_id not in expected_ids:
                raise DataContractError(f"unmatched measurement series_id {series_id}")
            row_id = row["row_id"]
            if not row_id.strip() or row_id in row_ids:
                raise DataContractError(f"blank or duplicate row_id {row_id!r}")
            indices = by_series.setdefault(series_id, set())
            if index in indices:
                raise DataContractError(f"duplicate measurement {index} in series_id {series_id}")
            values = sensor_values([row[channel] for channel in CHANNELS])
        except DataContractError as error:
            raise DataContractError(f"{path.name}:{line}: {error}") from error

        indices.add(index)
        row_ids.add(row_id)
        order_breaks += index < last_index.get(series_id, 0)
        last_index[series_id] = index
        if series_id in reference_ids:
            reference_count += 1
            for stats, number in zip(channel_stats, values, strict=True):
                stats.observe(number)

    if not by_series:
        raise DataContractError(f"{path.name}: no measurement windows")
    missing = (expected_ids or set()) - by_series.keys()
    if missing:
        raise DataContractError(
            f"{path.name}: {len(missing)} expected series missing, examples: {sorted(missing)[:5]}"
        )
    for series_id, indices in by_series.items():
        try:
            check_window_size(len(indices))
        except DataContractError as error:
            raise DataContractError(f"{path.name}: series_id {series_id}: {error}") from error

    audit = {
        "rows": len(row_ids),
        "windows": len(by_series),
        "window_length_histogram": {WINDOW_SIZE: len(by_series)},
        "order_breaks": order_breaks,
        "missing_or_invalid_sensor_values": 0,
        "duplicate_row_ids": 0,
        "duplicate_window_indices": 0,
    }
    if channel_stats:
        audit["train_reference"] = {
            "rows": reference_count,
            "channels": {
                channel: {"min": stats.minimum, "max": stats.maximum, "zeros": stats.zeros}
                for channel, stats in zip(CHANNELS, channel_stats, strict=True)
            },
        }
    return audit


def partition_audit(labels: dict[int, Label], assignment: dict[int, str]) -> dict:
    window_counts = Counter(label.group_id for label in labels.values())
    by_partition = {partition: Counter() for partition in PARTITIONS}
    partition_groups = {partition: set() for partition in PARTITIONS}
    class_groups: dict[str, set[int]] = {}
    for label in labels.values():
        partition = assignment[label.group_id]
        by_partition[partition][label.surface] += 1
        partition_groups[partition].add(label.group_id)
        class_groups.setdefault(label.surface, set()).add(label.group_id)
    intersections = {
        f"{left}/{right}": len(partition_groups[left] & partition_groups[right])
        for left, right in combinations(PARTITIONS, 2)
    }
    if any(intersections.values()):
        raise DataContractError("split partitions contain overlapping groups")
    groups_by_class_count = Counter(group for ids in class_groups.values() for group in ids)
    classes = Counter(label.surface for label in labels.values())
    return {
        "classes": classes,
        "groups": len(window_counts),
        "groups_per_class": {surface: len(ids) for surface, ids in class_groups.items()},
        "mixed_class_groups": sum(count > 1 for count in groups_by_class_count.values()),
        "windows_per_group_histogram": Counter(window_counts.values()),
        "partitions": {
            partition: {
                "groups": len(partition_groups[partition]),
                "windows": counts.total(),
                "classes": {surface: counts[surface] for surface in classes},
            }
            for partition, counts in by_partition.items()
        },
        "group_intersections": intersections,
    }


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def input_hashes(raw: Path) -> dict[str, str]:
    return {name: file_sha256(raw / name) for name in SOURCE_FILES}


def write_bundle(output: Path, files: dict[str, bytes]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name, content in files.items():
            (bundle / name).write_bytes(content)
        try:
            bundle.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            if {path.name for path in output.iterdir()} != files.keys() or any(
                (output / name).read_bytes() != content for name, content in files.items()
            ):
                raise DataContractError(
                    f"{output}: existing bundle differs, use a new output directory"
                ) from None


def prepare_data(raw: Path, output: Path, source: str) -> None:
    if source not in SOURCES:
        raise DataContractError(f"unsupported source {source!r}")
    if output.resolve().is_relative_to(raw.resolve()):
        raise DataContractError("output must be outside the raw input directory")
    hashes = input_hashes(raw)
    labels = read_labels(raw / "y_train.csv", source)
    kaggle_test_ids = read_submission_ids(raw / "sample_submission.csv")
    train_only_classes = []
    hard_tiles_groups = {
        label.group_id for label in labels.values() if label.surface == "hard_tiles"
    }
    if source == "career-con-2019" and len(hard_tiles_groups) == 1:
        train_only_classes.append("hard_tiles")
    assignment = assign_groups(labels, train_only_surface=next(iter(train_only_classes), None))
    reference_ids = {
        series for series, label in labels.items() if assignment[label.group_id] == "train"
    }
    train_audit = audit_measurements(raw / "X_train.csv", set(labels), reference_ids)
    test_audit = audit_measurements(raw / "X_test.csv", kaggle_test_ids, set())
    if input_hashes(raw) != hashes:
        raise DataContractError("raw inputs changed during preparation")

    lineage = {
        "source": source,
        "schema_version": SCHEMA_VERSION,
        "data_version": "sha256:" + hashlib.sha256(json_bytes(hashes)).hexdigest(),
        "raw_sha256": hashes,
    }
    split = json_bytes(
        {
            **lineage,
            "split_version": SPLIT_VERSION,
            "seed": SPLIT_SEED,
            "candidates": CANDIDATES,
            "train_only_classes": train_only_classes,
            "target_window_fractions": dict(zip(PARTITIONS, TARGET_FRACTIONS, strict=True)),
            "series": [
                {
                    "series_id": series,
                    "group_id": label.group_id,
                    "split": assignment[label.group_id],
                }
                for series, label in sorted(labels.items())
            ],
        }
    )
    audit = {
        **lineage,
        "split_sha256": hashlib.sha256(split).hexdigest(),
        "split_version": SPLIT_VERSION,
        "channels": CHANNELS,
        "train_only_classes": train_only_classes,
        "labelled_measurements": train_audit,
        "kaggle_test_measurements": test_audit,
        "labels": partition_audit(labels, assignment),
    }
    write_bundle(output, {"split.json": split, "audit.json": json_bytes(audit)})


def audit_test(path: Path, output: Path) -> None:
    digest = file_sha256(path)
    size_bytes = path.stat().st_size
    measurements = audit_measurements(path, expected_ids=None, reference_ids=set())
    if file_sha256(path) != digest:
        raise DataContractError("test input changed during audit")
    report = {
        "source": "provided-unlabelled-test-csv",
        "schema_version": SCHEMA_VERSION,
        "input_sha256": digest,
        "input_size_bytes": size_bytes,
        "channels": CHANNELS,
        "measurements": measurements,
        "submission_series_check": "not_run_without_sample_submission",
    }
    write_bundle(output, {"audit.json": json_bytes(report)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    full = commands.add_parser("prepare", help="validate all four CSVs and create a grouped split")
    full.add_argument("--raw", type=Path, default=Path("data/raw"))
    full.add_argument("--output", type=Path, default=Path("data/prepared"))
    full.add_argument("--source", choices=SOURCES, required=True)
    test = commands.add_parser("audit-test", help="audit an unlabelled measurement CSV")
    test.add_argument("--input", type=Path, required=True)
    test.add_argument("--output", type=Path, default=Path("data/test-audit"))
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_data(args.raw, args.output, args.source)
        else:
            audit_test(args.input, args.output)
    except (DataContractError, OSError, csv.Error, UnicodeError) as error:
        parser.exit(1, f"data preparation failed: {error}\n")
    print(f"Prepared {args.output}")


if __name__ == "__main__":
    main()

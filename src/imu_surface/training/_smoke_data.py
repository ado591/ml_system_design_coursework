"""Generate deterministic, deliberately synthetic data for smoke and CI runs."""

import csv
from collections.abc import Iterable
from pathlib import Path

from imu_surface.data_contract import (
    CHANNELS,
    LABEL_COLUMNS,
    MEASUREMENT_COLUMNS,
    SUBMISSION_COLUMNS,
)
from imu_surface.prepare_data import prepare_data


def write_csv(path: Path, header: tuple[str, ...], rows: Iterable[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def measurements(ids: Iterable[int]):
    for series in ids:
        center = 3 * (series % 2) + 0.01 * series
        for index in reversed(range(128)):
            values = [
                f"{center + 0.01 * channel + 0.001 * index:.3f}" for channel in range(len(CHANNELS))
            ]
            yield (f"{series}_{index}", series, index, *values)


def prepare_smoke(directory: Path) -> None:
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    write_csv(raw / "X_train.csv", MEASUREMENT_COLUMNS, measurements(range(12)))
    write_csv(
        raw / "y_train.csv",
        LABEL_COLUMNS,
        ((series, series // 2, ("carpet", "concrete")[series % 2]) for series in range(12)),
    )
    write_csv(raw / "X_test.csv", MEASUREMENT_COLUMNS, measurements([20]))
    write_csv(raw / "sample_submission.csv", SUBMISSION_COLUMNS, [(20, "carpet")])
    prepare_data(raw, directory / "prepared", "synthetic")

"""Shared input contract for CareerCon CSVs and model-facing IMU windows."""

from collections.abc import Iterable, Sequence
from math import isfinite

SCHEMA_VERSION = "imu-window-v1"
WINDOW_SIZE = 128
CHANNELS = (
    "orientation_X",
    "orientation_Y",
    "orientation_Z",
    "orientation_W",
    "angular_velocity_X",
    "angular_velocity_Y",
    "angular_velocity_Z",
    "linear_acceleration_X",
    "linear_acceleration_Y",
    "linear_acceleration_Z",
)
MEASUREMENT_COLUMNS = ("row_id", "series_id", "measurement_number", *CHANNELS)
LABEL_COLUMNS = ("series_id", "group_id", "surface")
SUBMISSION_COLUMNS = ("series_id", "surface")
SURFACES = frozenset(
    {
        "carpet",
        "concrete",
        "fine_concrete",
        "hard_tiles",
        "hard_tiles_large_space",
        "soft_pvc",
        "soft_tiles",
        "tiled",
        "wood",
    }
)


class DataContractError(ValueError):
    """The input cannot be used under the versioned data contract."""


def sensor_values(values: Sequence[str | float]) -> tuple[float, ...]:
    if len(values) != len(CHANNELS):
        raise DataContractError(f"expected {len(CHANNELS)} sensor channels")
    parsed = []
    for channel, value in zip(CHANNELS, values, strict=True):
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise DataContractError(f"{channel}: missing or invalid value") from error
        if not isfinite(number):
            raise DataContractError(f"{channel}: non-finite value")
        parsed.append(number)
    return tuple(parsed)


def check_measurement_number(index: int) -> None:
    if type(index) is not int or not 0 <= index < WINDOW_SIZE:
        raise DataContractError(f"measurement_number must be an integer in 0..{WINDOW_SIZE - 1}")


def check_window_size(count: int) -> None:
    if count != WINDOW_SIZE:
        raise DataContractError(f"expected {WINDOW_SIZE} distinct measurements, got {count}")


def canonical_window(
    samples: Iterable[tuple[int, Sequence[str | float]]],
) -> tuple[tuple[float, ...], ...]:
    """Build a time-major (128, 10) window in CHANNELS order from indexed samples."""
    by_index = {}
    for index, values in samples:
        check_measurement_number(index)
        if index in by_index:
            raise DataContractError(f"duplicate measurement_number {index}")
        by_index[index] = sensor_values(values)
    check_window_size(len(by_index))
    return tuple(by_index[index] for index in range(WINDOW_SIZE))

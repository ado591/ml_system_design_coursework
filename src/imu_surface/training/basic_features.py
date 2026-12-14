"""Versioned window statistics shared by tabular models."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from imu_surface.data_contract import CHANNELS, WINDOW_SIZE
from imu_surface.training.windows import Window

FEATURE_VERSION = "imu-basic-stats-v1"
STATISTICS = ("mean", "std", "min", "max", "median", "range")
FEATURE_NAMES = tuple(f"{channel}__{statistic}" for channel in CHANNELS for statistic in STATISTICS)


def extract_basic_features(
    windows: Sequence[Window], *, absolute_orientation: bool = True
) -> NDArray[np.float64]:
    """Return one row per window in FEATURE_NAMES order, optionally inertial only."""
    first_channel = 0 if absolute_orientation else 4
    width = (len(CHANNELS) - first_channel) * len(STATISTICS)
    if len(windows) == 0:
        return np.empty((0, width), dtype=np.float64)

    values = np.asarray(windows, dtype=np.float64)
    if values.shape != (len(windows), WINDOW_SIZE, len(CHANNELS)):
        raise ValueError(
            f"{FEATURE_VERSION} requires canonical {WINDOW_SIZE} × {len(CHANNELS)} windows"
        )

    values = values[:, :, first_channel:]
    minimum = values.min(axis=1)
    maximum = values.max(axis=1)
    features = np.stack(
        (
            values.mean(axis=1),
            values.std(axis=1, ddof=0),
            minimum,
            maximum,
            np.median(values, axis=1),
            maximum - minimum,
        ),
        axis=2,
    )
    return features.reshape(len(windows), width)

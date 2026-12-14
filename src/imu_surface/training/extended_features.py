"""Window-local IMU features for the ML-04 Random Forest study."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from imu_surface.data_contract import CHANNELS, WINDOW_SIZE
from imu_surface.training.basic_features import FEATURE_NAMES, extract_basic_features
from imu_surface.training.windows import Window

FEATURE_VERSION = "imu-extended-v1"
INERTIAL = CHANNELS[4:]
BANDS = ((0, 0.0625), (0.0625, 0.125), (0.125, 0.25), (0.25, 0.5))
LAGS = (1, 4, 16, 32)
MAGNITUDES = ("angular_velocity_norm", "linear_acceleration_norm")
GROUP_NAMES = {
    "statistics": ("q05", "q25", "q75", "q95", "iqr", "skewness", "excess_kurtosis"),
    "physical": ("mean", "std", "min", "max"),
    "dynamics": ("delta_mean", "delta_std", "delta_abs_mean", "delta_abs_max"),
    "energy": ("rms", "energy", "centered_rms"),
    "frequency": (
        "spectral_energy",
        "band_1_fraction",
        "band_2_fraction",
        "band_3_fraction",
        "band_4_fraction",
        "dominant_1_cycles_per_sample",
        "dominant_1_fraction",
        "dominant_2_cycles_per_sample",
        "dominant_2_fraction",
    ),
    "temporal": (*(f"autocorr_lag_{lag}" for lag in LAGS), "centered_zcr"),
    "correlation": tuple(
        f"{left}__{right}" for i, left in enumerate(INERTIAL) for right in INERTIAL[i + 1 :]
    ),
    "orientation_change": (
        "step_angle_mean_rad",
        "step_angle_std_rad",
        "step_angle_max_rad",
        "path_angle_rad",
        "end_angle_rad",
        "max_angle_from_start_rad",
    ),
}


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def center(values):
    # Subtract a sample first so a constant channel centers to exactly zero.
    shifted = values - values[:, :1]
    return shifted - shifted.mean(axis=1, keepdims=True)


def statistics(values):
    q05, q25, q75, q95 = np.quantile(values, [0.05, 0.25, 0.75, 0.95], axis=1)
    centered = center(values)
    scaled = ratio(centered, np.max(np.abs(centered), axis=1, keepdims=True))
    standardized = ratio(scaled, np.sqrt(np.mean(scaled**2, axis=1, keepdims=True)))
    return np.stack(
        (
            q05,
            q25,
            q75,
            q95,
            q75 - q25,
            np.mean(standardized**3, axis=1),
            np.where(np.ptp(values, axis=1) > 0, np.mean(standardized**4, axis=1) - 3, 0),
        ),
        axis=2,
    )


def physical(values):
    norms = np.stack(
        (np.hypot.reduce(values[:, :, :3], axis=2), np.hypot.reduce(values[:, :, 3:], axis=2)),
        axis=2,
    )
    return np.stack(
        (
            norms.mean(axis=1),
            norms.std(axis=1),
            norms.min(axis=1),
            norms.max(axis=1),
        ),
        axis=2,
    )


def dynamics(values):
    deltas = np.diff(values, axis=1)
    absolute = np.abs(deltas)
    return np.stack(
        (deltas.mean(axis=1), deltas.std(axis=1), absolute.mean(axis=1), absolute.max(axis=1)),
        axis=2,
    )


def energy(values):
    power = np.square(values)
    return np.stack(
        (
            np.sqrt(power.mean(axis=1)),
            power.sum(axis=1),
            np.sqrt(np.mean(center(values) ** 2, axis=1)),
        ),
        axis=2,
    )


def frequency(values):
    centered = center(values)
    spectrum = np.fft.rfft(centered, axis=1)
    power = np.abs(spectrum) ** 2 / WINDOW_SIZE
    power[:, 0] = 0
    power[:, 1:-1] *= 2  # Positive frequencies represent both sides except Nyquist.
    total = power.sum(axis=1)
    frequencies = np.fft.rfftfreq(WINDOW_SIZE)
    fractions = []
    for low, high in BANDS:
        mask = (frequencies >= low) & (frequencies < high)
        if high == 0.5:
            mask[-1] = True
        fractions.append(ratio(power[:, mask].sum(axis=1), total))
    indices = np.argsort(-power, axis=1, kind="stable")[:, :2]
    peaks = np.take_along_axis(power, indices, axis=1)
    return np.stack(
        (
            total,
            *fractions,
            np.where(peaks[:, 0] > 0, frequencies[indices[:, 0]], 0),
            ratio(peaks[:, 0], total),
            np.where(peaks[:, 1] > 0, frequencies[indices[:, 1]], 0),
            ratio(peaks[:, 1], total),
        ),
        axis=2,
    )


def temporal(values):
    centered = center(values)
    power = np.sum(centered**2, axis=1)
    autocorr = [
        ratio(np.sum(centered[:, :-lag] * centered[:, lag:], axis=1), power) for lag in LAGS
    ]
    before, after = centered[:, :-1], centered[:, 1:]
    crossings = ((before < 0) & (after > 0)) | ((before > 0) & (after < 0))
    return np.stack((*autocorr, crossings.mean(axis=1)), axis=2)


def correlation(values):
    centered = center(values)
    unit = ratio(centered, np.sqrt(np.sum(centered**2, axis=1, keepdims=True)))
    left, right = np.triu_indices(len(INERTIAL), k=1)
    return np.clip(np.sum(unit[:, :, left] * unit[:, :, right], axis=1), -1, 1)


def quaternion_angle(left, right):
    chord = np.minimum(np.linalg.norm(left - right, axis=2), np.linalg.norm(left + right, axis=2))
    return 4 * np.arcsin(np.clip(chord / 2, 0, 1))


def orientation_change(quaternions):
    scale = np.max(np.abs(quaternions), axis=2, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("orientation_change requires nonzero quaternions")
    scaled = quaternions / scale
    unit = scaled / np.linalg.norm(scaled, axis=2, keepdims=True)
    step = quaternion_angle(unit[:, :-1], unit[:, 1:])
    from_start = quaternion_angle(unit[:, :1], unit[:, 1:])
    return np.stack(
        (
            step.mean(axis=1),
            step.std(axis=1),
            step.max(axis=1),
            step.sum(axis=1),
            from_start[:, -1],
            from_start.max(axis=1),
        ),
        axis=1,
    )


EXTRACTORS = {
    "statistics": statistics,
    "physical": physical,
    "dynamics": dynamics,
    "energy": energy,
    "frequency": frequency,
    "temporal": temporal,
    "correlation": correlation,
    "orientation_change": orientation_change,
}


class ExtendedFeatures:
    def __init__(self, groups: Sequence[str], absolute_orientation: bool):
        if isinstance(groups, str) or not isinstance(groups, (list, tuple)):
            raise ValueError("feature_groups must be a sequence of group names")
        if type(absolute_orientation) is not bool:
            raise ValueError("absolute_orientation must be a boolean")
        if any(not isinstance(group, str) or group not in GROUP_NAMES for group in groups):
            raise ValueError("unknown feature group")
        if len(set(groups)) != len(groups):
            raise ValueError("duplicate feature group")
        self.groups = tuple(group for group in GROUP_NAMES if group in groups)
        self.absolute_orientation = absolute_orientation
        self.basic_names = (
            FEATURE_NAMES
            if absolute_orientation
            else tuple(name for name in FEATURE_NAMES if not name.startswith("orientation_"))
        )
        self.names = self.basic_names + tuple(
            name for group in self.groups for name in self.group_columns(group)
        )

    @staticmethod
    def group_columns(group):
        names = GROUP_NAMES[group]
        if group in {"orientation_change", "correlation"}:
            return tuple(f"{group}__{stat}" for stat in names)
        channels = MAGNITUDES if group == "physical" else INERTIAL
        return tuple(f"{group}__{channel}__{stat}" for channel in channels for stat in names)

    def __call__(self, windows: Sequence[Window]) -> NDArray[np.float64]:
        if not len(windows):
            return np.empty((0, len(self.names)), dtype=np.float64)
        values = np.asarray(windows, dtype=np.float64)
        if values.shape != (len(windows), WINDOW_SIZE, len(CHANNELS)):
            raise ValueError(f"{FEATURE_VERSION} requires canonical {WINDOW_SIZE} × 10 windows")
        if not np.isfinite(values).all():
            raise ValueError(f"{FEATURE_VERSION} requires finite sensor values")

        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                columns = [
                    extract_basic_features(values, absolute_orientation=self.absolute_orientation)
                ]
                for group in self.groups:
                    channels = (
                        values[:, :, :4] if group == "orientation_change" else values[:, :, 4:]
                    )
                    columns.append(EXTRACTORS[group](channels).reshape(len(windows), -1))
                features = np.concatenate(columns, axis=1)
        except FloatingPointError as error:
            raise ValueError(
                f"{FEATURE_VERSION}: sensor values overflow feature extraction"
            ) from error
        if not np.isfinite(features).all() or np.max(np.abs(features)) > np.finfo(np.float32).max:
            raise ValueError(f"{FEATURE_VERSION}: features exceed the Random Forest numeric range")
        return features

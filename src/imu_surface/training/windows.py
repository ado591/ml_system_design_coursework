"""The model-facing representation shared by training and serving."""

from collections.abc import Iterable, Sequence

from imu_surface.data_contract import canonical_window

Window = tuple[tuple[float, ...], ...]
Samples = Iterable[tuple[int, Sequence[str | float]]]


def transform_window(samples: Samples) -> Window:
    """Canonical time-major window containing only the ten sensor channels."""
    return canonical_window(samples)

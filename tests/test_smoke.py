from importlib.metadata import metadata

import imu_surface


def test_package_is_importable() -> None:
    assert imu_surface.__name__ == "imu_surface"


def test_project_distribution_is_installed() -> None:
    assert metadata("imu-surface")["Name"] == "imu-surface"

"""Build a tiny synthetic CatBoost bundle for serving checks."""

from math import sin
from pathlib import Path

from imu_surface.data_contract import SCHEMA_VERSION, SURFACES, WINDOW_SIZE
from imu_surface.prepare_data import file_sha256, json_bytes
from imu_surface.serving.artifact import FILES, Settings
from imu_surface.training.config import ModelConfig
from imu_surface.training.model import new_classifier, predict_samples, save_bundle

FIXTURE_VERSION = "synthetic-serving-fixture"
FIXTURE_RUN = "0" * 32


def build_fixture(path: Path) -> Settings:
    """Tiny synthetic CBM for integration checks, independent of course data."""
    classes = tuple(sorted(SURFACES))
    windows = [
        tuple(
            tuple(sin(index / (5 + channel)) + label + repeat / 10 for channel in range(10))
            for index in range(WINDOW_SIZE)
        )
        for label in range(len(classes))
        for repeat in range(2)
    ]
    config = ModelConfig(
        "imu_surface.training.catboost:make_model",
        {
            "feature_groups": ["statistics"],
            "absolute_orientation": False,
            "iterations": 4,
            "depth": 2,
            "loss_function": "MultiClass",
        },
    )
    model = new_classifier(config, 42)
    model.fit(windows, [label for label in classes for _ in range(2)])
    path.mkdir(parents=True, exist_ok=True)
    save_bundle(path / "model", model, config, 42, classes)
    (path / "policy.json").write_bytes(
        json_bytes(
            {
                "version": "careercon-abstention-v1",
                "min_score": 0.5,
                "reject_classes": ["hard_tiles"],
            }
        )
    )
    samples = [list(enumerate(window)) for window in windows]
    (path / "smoke.json").write_bytes(
        json_bytes(
            {
                "windows": samples,
                "expected": predict_samples(model, samples, classes),
            }
        )
    )
    write_manifest(path)
    return Settings(
        directory=path,
        version=FIXTURE_VERSION,
        digest=file_sha256(path / "candidate.json"),
        fit_run_id=FIXTURE_RUN,
        mode="evaluation",
    )


def write_manifest(path: Path) -> None:
    (path / "candidate.json").write_bytes(
        json_bytes(
            {
                "version": FIXTURE_VERSION,
                "fit_run_id": FIXTURE_RUN,
                "schema_version": SCHEMA_VERSION,
                "files": {name: file_sha256(path / name) for name in FILES},
            }
        )
    )


if __name__ == "__main__":
    import sys

    generated = build_fixture(Path(sys.argv[1]))
    print(f"IMU_MODEL_VERSION={generated.version}")
    print(f"IMU_MODEL_RUN_ID={generated.fit_run_id}")
    print(f"IMU_MODEL_SHA256={generated.digest}")
    print("IMU_EVALUATION_MODE=1")

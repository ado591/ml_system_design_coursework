import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mlflow import MlflowClient

from imu_surface.data_contract import DataContractError
from imu_surface.prepare_data import file_sha256
from imu_surface.training._smoke_data import prepare_smoke
from imu_surface.training.config import DataConfig
from imu_surface.training.data import CV_VERSION, assignments, load_development
from imu_surface.training.metrics import classification_metrics
from imu_surface.training.model import load_bundle, predict, predict_samples

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def synthetic(tmp_path):
    prepare_smoke(tmp_path)
    split = tmp_path / "prepared" / "split.json"
    return DataConfig(tmp_path / "raw", split, file_sha256(split))


def test_fixed_split_and_lineage_are_enforced(synthetic):
    development = load_development(synthetic)
    (fold,) = development.folds
    assert {row.group for row in fold.train}.isdisjoint(row.group for row in fold.validation)
    assert (len(fold.train), len(fold.validation)) == (4, 4)
    assert len(fold.train[0].window) == 128
    assert len(fold.train[0].window[0]) == 10

    with pytest.raises(DataContractError, match="pinned digest"):
        load_development(replace(synthetic, split_sha256="0" * 64))
    labels = synthetic.raw / "y_train.csv"
    labels.write_bytes(labels.read_bytes() + b"\n")
    with pytest.raises(DataContractError, match="y_train.csv: SHA-256"):
        load_development(synthetic)


def test_manifest_rejects_split_group():
    with pytest.raises(DataContractError, match="crosses partitions"):
        assignments(
            {
                "series": [
                    {"series_id": 1, "group_id": 7, "split": "train"},
                    {"series_id": 2, "group_id": 7, "split": "validation"},
                ]
            }
        )


def cv_config(data, validation_groups):
    cv = data.split.parent / "cv.json"
    cv.write_text(
        json.dumps(
            {
                "version": CV_VERSION,
                "split_sha256": data.split_sha256,
                "folds": [
                    {"name": f"cv-{i}", "validation_groups": groups}
                    for i, groups in enumerate(validation_groups)
                ],
            }
        ),
        encoding="utf-8",
    )
    return replace(data, cv=cv, cv_sha256=file_sha256(cv))


def test_cv_folds_cover_development_and_exclude_holdout(synthetic):
    split = assignments(json.loads(synthetic.split.read_bytes()))
    groups = sorted({row.group for row in split.values() if row.partition != "holdout"})
    holdout = sorted({row.group for row in split.values() if row.partition == "holdout"})
    cv = cv_config(synthetic, [groups[:3], groups[3:]])
    development = load_development(cv)
    assert development.lineage["oof_windows"] == 8
    for fold in development.folds:
        assert {row.group for row in fold.train}.isdisjoint(row.group for row in fold.validation)
        assert not {row.group for row in fold.train + fold.validation}.intersection(holdout)
    with pytest.raises(DataContractError, match="ineligible"):
        load_development(cv_config(synthetic, [groups[:3], [groups[3], *holdout]]))
    with pytest.raises(DataContractError, match="duplicate"):
        load_development(cv_config(synthetic, [groups[:3], groups[2:]]))


def test_metrics_handle_absent_class_and_false_positive():
    metrics = classification_metrics(
        ["carpet", "carpet", "concrete"],
        ["carpet", "hard_tiles", "concrete"],
        ("carpet", "concrete", "hard_tiles", "wood"),
    )
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 1) / 2)
    assert metrics["per_class"]["hard_tiles"] == {
        "precision": 0.0,
        "recall": None,
        "f1": None,
        "support": 0,
        "predicted": 1,
    }
    assert metrics["per_class"]["wood"]["precision"] is None
    assert metrics["confusion_matrix"]["carpet"]["hard_tiles"] == 1


def cli_run(data, tmp_path, *, batch_size=1):
    output = tmp_path / "runs"
    journal = tmp_path / "EXPERIMENTS.md"
    config_path = tmp_path / "run.toml"
    cv = f'cv = "{data.cv}"\ncv_sha256 = "{data.cv_sha256}"' if data.cv else ""
    config_path.write_text(
        (ROOT / "configs/training/smoke.toml")
        .read_text()
        .replace("../../artifacts/ml-00-smoke/raw", str(data.raw))
        .replace("../../artifacts/ml-00-smoke/prepared/split.json", str(data.split))
        .replace('split_sha256 = "', f'{cv}\nsplit_sha256 = "')
        .replace("batch_size = 1", f"batch_size = {batch_size}"),
        encoding="utf-8",
    )
    uri = (tmp_path / "mlruns").as_uri()
    env = os.environ | {"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "imu_surface.train",
            "run",
            str(config_path),
            "--output-root",
            str(output),
            "--journal",
            str(journal),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    (run_path,) = output.iterdir()
    client = MlflowClient(tracking_uri=uri)
    return result, client, run_path, journal


def test_cli_smoke_mlflow_oof_and_serving_parity(synthetic, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    result, client, run_path, journal = cli_run(synthetic, tmp_path)
    assert result.returncode == 0, result.stderr
    run = client.get_run(run_path.name)
    assert run.info.status == "FINISHED"
    assert run.data.params["split_sha256"] == synthetic.split_sha256
    assert run.data.metrics["oof/macro_f1"] == 1
    assert run.data.metrics["fold_summary/macro_f1_mean"] == 1
    assert run.data.metrics["fold_summary/macro_f1_std"] == 0
    assert run.data.metrics["oof/peak_rss_bytes"] > 0
    assert run_path.name in journal.read_text()
    assert {
        "config.toml",
        "folds",
        "journal-row.md",
        "oof.csv",
        "provenance.json",
        "summary.json",
    } == {item.path for item in client.list_artifacts(run_path.name)}
    provenance = json.loads((run_path / "provenance.json").read_bytes())
    assert len(provenance["git_commit"]) == 40
    assert provenance["dependencies"]["mlflow-skinny"]
    assert provenance["config"]["experiment"]["seed"] == 42

    development = load_development(synthetic)
    (fold,) = development.folds
    with (run_path / "oof.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {int(row["series_id"]) for row in rows} == {
        example.series for example in fold.validation
    }
    path = run_path / "folds" / "fixed-validation"
    model, classes = load_bundle(path / "model")
    window = fold.validation[0].window
    assert predict(model, [window], classes) == predict_samples(
        model, [reversed(tuple(enumerate(window)))], classes
    )
    payload = path / "model" / "payload"
    state = json.loads(payload.read_bytes())
    train_center = sum(sample[0] for row in fold.train for sample in row.window) / (4 * 128)
    assert state["center"] == pytest.approx(train_center)
    report = json.loads((path / "metrics.json").read_bytes())
    assert len(report["inference_ns"]) == 10
    assert report["model_bytes"] == sum(f.stat().st_size for f in (path / "model").iterdir())
    payload.write_bytes(payload.read_bytes() + b" ")
    with pytest.raises(ValueError, match="integrity"):
        load_bundle(path / "model")


def test_failed_run_keeps_completed_fold(synthetic, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    split = assignments(json.loads(synthetic.split.read_bytes()))
    groups = sorted({row.group for row in split.values() if row.partition != "holdout"})
    data = cv_config(synthetic, [groups[:3], groups[3:]])
    result, client, run_path, journal = cli_run(data, tmp_path, batch_size=3)
    assert result.returncode == 1
    assert "larger than validation" in result.stderr
    run = client.get_run(run_path.name)
    assert run.info.status == "FAILED"
    assert run.data.metrics["fold/accuracy"] == 1
    assert "oof/accuracy" not in run.data.metrics
    summary = json.loads((run_path / "summary.json").read_bytes())
    assert [fold["status"] for fold in summary["folds"]] == ["FINISHED", "FAILED"]
    assert summary["fold_quality"]["fold_count"] == 1
    assert "larger than validation" in summary["failure"]
    assert "FAILED" in journal.read_text()

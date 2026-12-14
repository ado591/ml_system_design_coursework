"""MLflow tracking plus a local copy of each run's experiment evidence."""

import fcntl
import os
import platform
import subprocess
from importlib.metadata import distributions
from pathlib import Path
from time import time_ns
from urllib.parse import urlparse

from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.exceptions import MlflowException

from imu_surface.prepare_data import json_bytes
from imu_surface.training.benchmark import machine_profile

EXPERIMENT_NAME = "imu-surface-development"


def tracking_client() -> MlflowClient:
    uri = os.environ.get("MLFLOW_TRACKING_URI") or Path("mlruns").resolve().as_uri()
    if urlparse(uri).scheme in {"", "file"}:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    return MlflowClient(tracking_uri=uri)


def start_run(client: MlflowClient):
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is not None:
        experiment_id = experiment.experiment_id
    else:
        try:
            experiment_id = client.create_experiment(EXPERIMENT_NAME)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment_id = client.get_experiment_by_name(EXPERIMENT_NAME).experiment_id
    return client.create_run(experiment_id, tags={"stage": "development"})


def git_value(*args: str) -> str:
    result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def provenance(command: list[str]) -> dict:
    return {
        "command": command,
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_status_porcelain": git_value("status", "--porcelain"),
        "python": platform.python_version(),
        "dependencies": {item.metadata["Name"]: item.version for item in distributions()},
        "hardware": machine_profile(),
    }


def write_json(path: Path, data: dict) -> None:
    path.write_bytes(json_bytes(data))


def log_metrics(client: MlflowClient, run_id: str, report: dict) -> None:
    timestamp = time_ns() // 1_000_000
    items = []
    for step, fold in enumerate(report["folds"]):
        items.extend(
            Metric(f"fold/{key}", value, timestamp, step)
            for key, value in numeric_metrics(fold).items()
        )
    items.extend(
        Metric(f"oof/{key}", value, timestamp, 0) for key, value in numeric_metrics(report).items()
    )
    fold_quality = report.get("fold_quality", {})
    for metric in ("accuracy", "macro_f1"):
        items.extend(
            Metric(f"fold_summary/{metric}_{statistic}", value, timestamp, 0)
            for statistic, value in fold_quality.get(metric, {}).items()
        )
    if items:
        client.log_batch(run_id, metrics=items)


def numeric_metrics(result: dict) -> dict:
    quality = result.get("quality", {})
    return (
        {key: quality[key] for key in ("accuracy", "macro_f1") if key in quality}
        | {
            key: result[key]
            for key in ("fit_seconds", "fit_feature_seconds", "model_bytes", "peak_rss_bytes")
            if key in result
        }
        | result.get("latency", {})
        | {f"feature_{key}": value for key, value in result.get("feature_latency", {}).items()}
    )


def journal_row(run_id: str, report: dict, info: dict) -> str:
    config = info.get("config", {}).get("experiment", {})
    lineage = report.get("data", {})
    quality = report.get("quality", {})
    latency = report.get("latency", {})
    size = report.get("model_bytes")
    fields = (
        config.get("name", "—"),
        config.get("task", "—"),
        info.get("config", {}).get("model", {}).get("factory", "—"),
        report["status"],
        run_id,
        info.get("git_commit", "—"),
        (
            f"{lineage.get('source', '—')} {lineage.get('data_version', '—')}, "
            f"{lineage.get('split_sha256', '—')}, seed {config.get('seed', '—')}"
        ),
        quality.get("accuracy", "—"),
        quality.get("macro_f1", "—"),
        "summary.json → quality.per_class" if quality else "—",
        report.get("fit_seconds", "—"),
        f"p95 {latency['p95_ms']:.6g}" if latency else "—",
        f"{size / 2**20:.6g}" if size is not None else "—",
        report.get("failure", f"Сравнение: {config.get('baseline', '—')}"),
    )
    cells = [" ".join(str(value).splitlines()).replace("|", "&#124;") for value in fields]
    return "| " + " | ".join(cells) + " |\n"


def append_journal(path: Path, row: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(row)
        handle.flush()

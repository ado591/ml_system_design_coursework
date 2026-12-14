"""Fit isolated fold models and preserve development evaluation evidence."""

import csv
import json
import sys
from dataclasses import asdict
from math import isclose
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter_ns

from imu_surface.training._smoke_model import SMOKE_FACTORY
from imu_surface.training.benchmark import latency_statistics, measure_inference, peak_rss_bytes
from imu_surface.training.config import Config, load_config
from imu_surface.training.data import Development, Fold, load_development
from imu_surface.training.metrics import classification_metrics
from imu_surface.training.model import (
    load_bundle,
    new_classifier,
    predict,
    predict_samples,
    save_bundle,
)
from imu_surface.training.tracking import (
    append_journal,
    journal_row,
    log_metrics,
    provenance,
    start_run,
    tracking_client,
    write_json,
)


def score_rows(rows: list[dict], classes: tuple[str, ...]) -> dict:
    return classification_metrics(
        [row["surface"] for row in rows], [row["prediction"] for row in rows], classes
    )


def write_oof(path: Path, rows: list[dict], classes: tuple[str, ...]) -> None:
    fields = ("fold", "series_id", "group_id", "surface", "prediction")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, *(f"p:{label}" for label in classes)])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["series_id"]))


def evaluate_fold(
    fold: Fold,
    config: Config,
    classes: tuple[str, ...],
    output: Path,
    evidence: dict,
    oof: list[dict],
) -> None:
    if len(fold.validation) < config.benchmark.batch_size:
        raise ValueError(f"{fold.name}: benchmark batch is larger than validation")
    seed = config.experiment.seed
    model = new_classifier(config.model, seed)
    evidence["fit_device"] = model.device
    train = [example.window for example in fold.train]
    labels = [example.surface for example in fold.train]
    fit_grouped = getattr(model, "fit_grouped", None)
    start = perf_counter_ns()
    try:
        if fit_grouped is not None:
            fit_grouped(train, labels, [example.group for example in fold.train])
        elif getattr(model, "early_stopping_rounds", None) is not None:
            if config.data.cv is not None:
                raise ValueError("early stopping is only supported on fixed tuning validation")
            model.fit(
                train,
                labels,
                validation=(
                    [example.window for example in fold.validation],
                    [example.surface for example in fold.validation],
                ),
            )
        else:
            model.fit(train, labels)
        if hasattr(model, "tree_count"):
            evidence["tree_count"] = model.tree_count
        evidence["fit_completed"] = True
    finally:
        evidence["fit_seconds"] = (perf_counter_ns() - start) / 1e9
        if hasattr(model, "training_history"):
            write_json(output / "learning-curve.json", model.training_history)
        if hasattr(model, "fit_feature_seconds"):
            evidence["fit_feature_seconds"] = model.fit_feature_seconds

    validation = [example.window for example in fold.validation]
    scores = predict(model, validation, classes)
    rows = [
        {
            "fold": fold.name,
            "series_id": example.series,
            "group_id": example.group,
            "surface": example.surface,
            "prediction": max(values, key=values.__getitem__),
            **{f"p:{label}": prob for label, prob in values.items()},
        }
        for example, values in zip(fold.validation, scores, strict=True)
    ]
    evidence["quality"] = score_rows(rows, classes)
    oof.extend(rows)

    bundle = output / "model"
    evidence["model_bytes"] = save_bundle(bundle, model, config.model, seed, classes)
    restored, restored_classes = load_bundle(bundle)
    evidence["device"] = restored.device
    size = config.benchmark.batch_size
    samples = [tuple(enumerate(window)) for window in validation[:size]]

    def infer():
        return predict_samples(restored, samples, restored_classes)

    # Align validation scoring and the timed serving path before measuring.
    expected = predict(model, validation[:size], classes)
    for before, after in zip(expected, infer(), strict=True):
        same_class = max(before, key=before.__getitem__) == max(after, key=after.__getitem__)
        if not same_class or any(
            not isclose(before[label], after[label], abs_tol=1e-6) for label in classes
        ):
            raise ValueError(
                f"{fold.name}: loaded model predictions differ from validation scoring"
            )
    timings = evidence["inference_ns"]
    measure_inference(infer, config.benchmark, timings)

    extract_features = getattr(restored, "extract_features", None)
    if extract_features is not None:
        feature_timings = evidence["feature_ns"] = []
        measure_inference(
            lambda: extract_features(validation[:size]), config.benchmark, feature_timings
        )

    feature_importance = getattr(restored, "feature_importance", None)
    if feature_importance is not None:
        evidence["feature_importance"] = feature_importance()


def train(
    config: Config, development: Development, output: Path, report: dict, rows: list[dict]
) -> None:
    classes = development.classes
    if config.model.factory == SMOKE_FACTORY and development.source != "synthetic":
        raise ValueError("the smoke adapter requires synthetic data")
    report["classes"] = classes
    for fold in development.folds:
        folder = output / "folds" / fold.name
        folder.mkdir(parents=True)
        evidence = {
            "fold": fold.name,
            "train_windows": len(fold.train),
            "validation_windows": len(fold.validation),
            "train_groups": sorted({row.group for row in fold.train}),
            "validation_groups": sorted({row.group for row in fold.validation}),
            "inference_ns": [],
            "status": "FAILED",
            "fit_completed": False,
        }
        report["folds"].append(evidence)
        try:
            evaluate_fold(fold, config, classes, folder, evidence, rows)
            evidence["status"] = "FINISHED"
        finally:
            if evidence["inference_ns"]:
                evidence["latency"] = latency_statistics(
                    evidence["inference_ns"], config.benchmark.batch_size
                )
            if evidence.get("feature_ns"):
                evidence["feature_latency"] = latency_statistics(
                    evidence["feature_ns"], config.benchmark.batch_size
                )
            write_json(folder / "metrics.json", evidence)

    if len(rows) != development.lineage["oof_windows"] or len(rows) != len(
        {row["series_id"] for row in rows}
    ):
        raise ValueError("OOF coverage differs from the evaluation plan")
    report["quality"] = score_rows(rows, classes)


def consolidate(report: dict, batch_size: int) -> None:
    folds = report["folds"]
    fit = [fold["fit_seconds"] for fold in folds if "fit_seconds" in fold]
    sizes = [fold["model_bytes"] for fold in folds if "model_bytes" in fold]
    timings = [timing for fold in folds for timing in fold["inference_ns"]]
    quality = [fold["quality"] for fold in folds if fold["status"] == "FINISHED"]
    if quality:
        statistics = {}
        for metric in ("accuracy", "macro_f1"):
            values = [fold[metric] for fold in quality]
            statistics[metric] = {"mean": mean(values), "std": pstdev(values)}
        report["fold_quality"] = {"fold_count": len(quality), **statistics}
    if fit:
        report["fit_seconds"] = sum(fit)
    feature_fit = [fold["fit_feature_seconds"] for fold in folds if "fit_feature_seconds" in fold]
    if feature_fit:
        report["fit_feature_seconds"] = sum(feature_fit)
    feature_timings = [timing for fold in folds for timing in fold.get("feature_ns", [])]
    if feature_timings:
        report["feature_latency"] = latency_statistics(feature_timings, batch_size)
    if sizes:
        report["model_bytes"] = max(sizes)
    if timings:
        report["latency"] = latency_statistics(timings, batch_size)


def run_experiment(
    config_path: Path,
    journal: Path,
    output_root: Path,
    command: list[str],
    *,
    tuning_data: Development | None = None,
) -> Path:
    client = tracking_client()
    run = start_run(client)
    run_id = run.info.run_id
    output = output_root / run_id
    print(f"MLflow run {run_id} · local evidence {output}", flush=True)

    report = {"run_id": run_id, "status": "FAILED", "folds": []}
    info = {}
    rows = []
    batch_size = 1
    failure = None
    try:
        output.mkdir(parents=True)
        info = provenance(command)
        config_bytes = config_path.read_bytes()
        config = load_config(config_path, config_bytes)
        batch_size = config.benchmark.batch_size
        info["config"] = json.loads(json.dumps(asdict(config), default=str))
        (output / "config.toml").write_bytes(config_bytes)
        client.set_tag(run_id, "mlflow.runName", config.experiment.name)
        client.set_tag(run_id, "task", config.experiment.task)
        client.set_tag(run_id, "git_commit", info["git_commit"])
        client.set_tag(run_id, "git_dirty", bool(info["git_status_porcelain"]))
        client.log_param(run_id, "model", config.model.factory)
        for key, value in config.model.params.items():
            client.log_param(run_id, f"model.{key}", value)
        for key, value in vars(config.experiment).items():
            client.log_param(run_id, key, value)
        for key, value in vars(config.benchmark).items():
            client.log_param(run_id, key, value)
        client.log_param(run_id, "split_sha256", config.data.split_sha256)
        if config.data.cv_sha256:
            client.log_param(run_id, "cv_sha256", config.data.cv_sha256)
        if tuning_data is not None and (
            config.data.cv is not None
            or tuning_data.lineage["evaluation"] != "fixed-validation"
            or tuning_data.lineage["split_sha256"] != config.data.split_sha256
        ):
            raise ValueError("preloaded tuning data must match the pinned fixed split")
        development = tuning_data if tuning_data is not None else load_development(config.data)
        report["data"] = development.lineage
        for key in ("source", "data_version", "schema_version", "split_version", "evaluation"):
            client.log_param(run_id, key, development.lineage[key])
        train(config, development, output, report, rows)
        report["status"] = "FINISHED"
    except (Exception, KeyboardInterrupt) as error:
        failure = error
        report["failure"] = f"{type(error).__name__}: {error}"

    report["peak_rss_bytes"] = peak_rss_bytes()
    consolidate(report, batch_size)
    try:
        if rows:
            write_oof(output / "oof.csv", rows, report["classes"])
        write_json(output / "provenance.json", info or {"command": command})
        write_json(output / "summary.json", report)
        row = journal_row(run_id, report, info)
        (output / "journal-row.md").write_text(row, encoding="utf-8")
        log_metrics(client, run_id, report)
        client.log_artifacts(run_id, str(output))
    except (Exception, KeyboardInterrupt) as error:
        failure = failure or error
        report["status"] = "FAILED"
        report.setdefault("failure", f"Evidence publication failed: {error}")
        print(f"Evidence publication failed for {run_id}: {error}", file=sys.stderr)
        if output.is_dir():
            write_json(output / "summary.json", report)
            (output / "journal-row.md").write_text(
                journal_row(run_id, report, info), encoding="utf-8"
            )
    finally:
        try:
            append_journal(journal, journal_row(run_id, report, info))
        finally:
            client.set_terminated(run_id, report["status"])
    if failure is not None:
        raise failure
    return output

"""Evaluate ML-09 on saved development OOF and benchmark the restored models."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from shutil import copyfile

from imu_surface.prepare_data import file_sha256, nonnegative_integer
from imu_surface.training.benchmark import latency_statistics, measure_inference, peak_rss_bytes
from imu_surface.training.config import load_config
from imu_surface.training.data import Fold, load_development
from imu_surface.training.ensemble import FACTORIES, VERSION, WEIGHTS, blend, load_ensemble
from imu_surface.training.model import predict_samples
from imu_surface.training.runner import consolidate, score_rows, write_oof
from imu_surface.training.tracking import (
    append_journal,
    journal_row,
    log_metrics,
    provenance,
    start_run,
    tracking_client,
    write_json,
)

SOURCES = {
    "catboost": ("ml-05", "865529bd88ad44f080d50dd8a93eaf22"),
    "cnn": ("ml-07", "cb553081b6914b7dbe7e7292a6b5b126"),
}
MODELS = (*SOURCES, "ensemble")


def read_oof(path: Path, classes: tuple[str, ...], assignments: dict) -> dict[int, dict]:
    probabilities = [f"p:{label}" for label in classes]
    fields = ["fold", "series_id", "group_id", "surface", "prediction", *probabilities]
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"{path}: OOF columns or class order differ")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: unexpected OOF row width")
            series = nonnegative_integer(row["series_id"], "series_id")
            group = nonnegative_integer(row["group_id"], "group_id")
            if series in rows or assignments.get(series) != (row["fold"], group, row["surface"]):
                raise ValueError(f"{path}: duplicate or mismatched OOF assignment for {series}")
            values = {label: float(row[f"p:{label}"]) for label in classes}
            if (
                any(not isfinite(p) or not 0 <= p <= 1 for p in values.values())
                or not isclose(sum(values.values()), 1, abs_tol=1e-6)
                or row["prediction"] != max(values, key=values.__getitem__)
            ):
                raise ValueError(f"{path}: invalid OOF probabilities or prediction for {series}")
            rows[series] = {
                **row,
                "series_id": series,
                "group_id": group,
                **{f"p:{label}": p for label, p in values.items()},
            }
    if rows.keys() != assignments.keys():
        raise ValueError(f"{path}: incomplete OOF coverage")
    return rows


def vote(catboost: dict, cnn: dict, classes: tuple[str, ...]) -> dict:
    scores = blend(
        {label: catboost[f"p:{label}"] for label in classes},
        {label: cnn[f"p:{label}"] for label in classes},
        classes,
    )
    return {
        **catboost,
        "prediction": max(scores, key=scores.__getitem__),
        **{f"p:{label}": p for label, p in scores.items()},
    }


def copy_pair(directory: Path, fold: str, source_root: Path, configs: dict, classes: tuple) -> dict:
    sizes = {}
    members = {}
    for name, (_, run_id) in SOURCES.items():
        original = source_root / run_id / "folds" / fold / "model"
        target = directory / name
        target.mkdir(parents=True)
        files = ("bundle.json", "payload")
        for filename in files:
            copyfile(original / filename, target / filename)
        sizes[name] = sum((target / filename).stat().st_size for filename in files)
        metadata = json.loads((target / "bundle.json").read_bytes())
        config = configs[name]
        if metadata["seed"] != config.experiment.seed or metadata["params"] != config.model.params:
            raise ValueError(f"{fold}/{name}: bundle parameters or seed differ from the source")
        members[name] = {
            "run_id": run_id,
            "bundle_sha256": file_sha256(target / "bundle.json"),
        }
    manifest = directory / "ensemble.json"
    write_json(
        manifest,
        {
            "version": VERSION,
            "fold": fold,
            "classes": classes,
            "weights": WEIGHTS,
            "members": members,
        },
    )
    sizes["ensemble"] = sum(sizes.values()) + manifest.stat().st_size
    return sizes


def check_parity(infer, samples: list, rows: list[dict], classes: tuple[str, ...]) -> None:
    for row, scores in zip(rows, infer(samples), strict=True):
        if max(scores, key=scores.__getitem__) != row["prediction"] or any(
            not isclose(scores[label], row[f"p:{label}"], abs_tol=1e-6) for label in classes
        ):
            raise ValueError(f"saved bundle differs from OOF for series {row['series_id']}")


def evaluate_fold(
    fold: Fold, directory: Path, source_root: Path, configs: dict, rows: dict, report: dict
) -> None:
    classes = report["classes"]
    benchmark = configs["catboost"].benchmark
    samples = [tuple(enumerate(example.window)) for example in fold.validation]
    if len(samples) < benchmark.batch_size:
        raise ValueError(f"{fold.name}: benchmark batch is larger than validation")
    sizes = copy_pair(directory, fold.name, source_root, configs, classes)
    ensemble = load_ensemble(directory)
    models = {"catboost": ensemble.catboost, "cnn": ensemble.cnn, "ensemble": ensemble}
    batch = samples[: benchmark.batch_size]
    for name, model in models.items():
        evidence = {
            "fold": fold.name,
            "status": "FAILED",
            "model_bytes": sizes[name],
            "inference_ns": [],
        }
        report["comparison"][name]["folds"].append(evidence)
        fold_rows = [rows[name][example.series] for example in fold.validation]
        evidence["quality"] = score_rows(fold_rows, classes)

        def infer(windows, model=model):
            return predict_samples(model, windows, classes)

        try:
            check_parity(infer, samples, fold_rows, classes)
            evidence["parity_windows"] = len(samples)
            measure_inference(lambda: infer(batch), benchmark, evidence["inference_ns"])
            evidence["status"] = "FINISHED"
        finally:
            if evidence["inference_ns"]:
                evidence["latency"] = latency_statistics(
                    evidence["inference_ns"], benchmark.batch_size
                )


def evaluate(source_root: Path, output: Path, report: dict, info: dict) -> None:
    configs = {}
    for name, (task, _) in SOURCES.items():
        path = Path(f"configs/training/{task}.toml")
        configs[name] = load_config(path, path.read_bytes())
    baseline = configs["catboost"]
    if (
        baseline.data != configs["cnn"].data
        or baseline.benchmark != configs["cnn"].benchmark
        or baseline.data.cv is None
    ):
        raise ValueError("source configurations must share pinned CV and benchmark settings")
    info["config"]["benchmark"] = vars(baseline.benchmark)
    development = load_development(baseline.data)
    classes = report["classes"] = development.classes
    report["data"] = development.lineage
    assignments = {
        row.series: (fold.name, row.group, row.surface)
        for fold in development.folds
        for row in fold.validation
    }
    rows = {}
    info["sources"] = {}
    for name, (_, run_id) in SOURCES.items():
        root = source_root / run_id
        summary = json.loads((root / "summary.json").read_bytes())
        source_info = json.loads((root / "provenance.json").read_bytes())
        config = configs[name]
        if (
            summary["run_id"] != run_id
            or summary["status"] != "FINISHED"
            or tuple(summary["classes"]) != classes
            or summary["data"] != development.lineage
            or source_info["config"]["experiment"] != vars(config.experiment)
            or source_info["config"]["model"] != vars(config.model)
            or config.model.factory != FACTORIES[name]
        ):
            raise ValueError(f"{name}: incompatible completed source run")
        comparison = report["comparison"][name]
        comparison["fit_seconds"] = summary["fit_seconds"]
        oof = root / "oof.csv"
        rows[name] = read_oof(oof, classes, assignments)
        comparison["quality"] = score_rows(list(rows[name].values()), classes)
        if comparison["quality"] != summary["quality"]:
            raise ValueError(f"{name}: OOF metrics differ from the source run")
        info["sources"][name] = {
            "run_id": run_id,
            "git_commit": source_info["git_commit"],
            "oof_sha256": file_sha256(oof),
            "model": vars(config.model),
            "seed": config.experiment.seed,
        }

    rows["ensemble"] = {
        series: vote(rows["catboost"][series], rows["cnn"][series], classes)
        for series in assignments
    }
    groups = defaultdict(list)
    for series, (_, group, _) in assignments.items():
        groups[group].append(series)
    report["group_correct_counts"] = {
        group: {
            "support": len(series_ids),
            **{
                name: sum(
                    rows[name][series]["prediction"] == rows[name][series]["surface"]
                    for series in series_ids
                )
                for name in MODELS
            },
        }
        for group, series_ids in sorted(groups.items())
    }
    report["quality"] = score_rows(list(rows["ensemble"].values()), classes)
    report["comparison"]["ensemble"]["quality"] = report["quality"]
    write_oof(output / "oof.csv", list(rows["ensemble"].values()), classes)

    for fold in development.folds:
        evaluate_fold(fold, output / "folds" / fold.name, source_root, configs, rows, report)


def run_experiment(source_root: Path, output_root: Path, journal: Path, command: list[str]) -> Path:
    client = tracking_client()
    run_id = start_run(client).info.run_id
    output = output_root / run_id
    print(f"MLflow run {run_id} · local evidence {output}", flush=True)
    comparison = {name: {"folds": []} for name in MODELS}
    report = {
        "run_id": run_id,
        "status": "FAILED",
        "fit_seconds": 0.0,
        "folds": comparison["ensemble"]["folds"],
        "comparison": comparison,
    }
    info = {
        "command": command,
        "config": {
            "experiment": {
                "task": "ML-09",
                "name": "ml-09-soft-voting",
                "seed": 42,
                "baseline": f"ML-05 CatBoost ({SOURCES['catboost'][1]})",
            },
            "model": {"factory": VERSION, "weights": WEIGHTS},
        },
    }
    failure = None
    try:
        output.mkdir(parents=True)
        info.update(provenance(command))
        info["hardware"].update(
            fit_scope="no fit; source fit times copied from completed runs",
            size_scope="largest fold; ensemble.json plus both component bundles",
        )
        client.set_tag(run_id, "mlflow.runName", "ml-09-soft-voting")
        client.set_tag(run_id, "task", "ML-09")
        client.set_tag(run_id, "git_commit", info["git_commit"])
        client.set_tag(run_id, "git_dirty", bool(info["git_status_porcelain"]))
        evaluate(source_root, output, report, info)
        for key in ("source", "data_version", "schema_version", "split_sha256", "cv_sha256"):
            client.log_param(run_id, key, report["data"][key])
        for name, (_, source_run) in SOURCES.items():
            client.log_param(run_id, f"{name}_run_id", source_run)
            client.log_param(run_id, f"{name}_weight", WEIGHTS[name])
        client.log_param(run_id, "model", VERSION)
        client.log_param(run_id, "seed", info["config"]["experiment"]["seed"])
        for key, value in info["config"]["benchmark"].items():
            client.log_param(run_id, key, value)
        report["status"] = "FINISHED"
    except (Exception, KeyboardInterrupt) as error:
        failure = error
        report["failure"] = f"{type(error).__name__}: {error}"

    report["peak_rss_bytes"] = peak_rss_bytes()
    batch_size = info["config"].get("benchmark", {}).get("batch_size", 1)
    for result in comparison.values():
        consolidate(result, batch_size)
    for key in ("model_bytes", "latency", "fold_quality"):
        if key in comparison["ensemble"]:
            report[key] = comparison["ensemble"][key]
    try:
        write_json(output / "provenance.json", info)
        write_json(output / "summary.json", report)
        log_metrics(client, run_id, report)
        (output / "journal-row.md").write_text(journal_row(run_id, report, info), encoding="utf-8")
        client.log_artifacts(run_id, str(output))
    except (Exception, KeyboardInterrupt) as error:
        failure = failure or error
        report["status"] = "FAILED"
        report.setdefault("failure", f"Evidence publication failed: {error}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--journal", type=Path, default=Path("EXPERIMENTS.md"))
    args = parser.parse_args()
    command = [sys.executable, "-m", __spec__.name, *sys.argv[1:]]
    print(run_experiment(args.source_root, args.output_root, args.journal, command))


if __name__ == "__main__":
    main()

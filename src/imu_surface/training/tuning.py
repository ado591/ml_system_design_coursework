"""Bounded CatBoost selection on the original DATA-01 development validation."""

import json
import tomllib
from copy import deepcopy
from dataclasses import replace
from os.path import relpath
from pathlib import Path
from time import perf_counter

import optuna
from catboost import CatBoostError
from optuna.trial import TrialState

from imu_surface.training.config import load_config
from imu_surface.training.data import load_development
from imu_surface.training.runner import run_experiment
from imu_surface.training.tracking import tracking_client, write_json

CATBOOST_FACTORY = "imu_surface.training.catboost:make_model"


def write_config(path: Path, source: Path, document: dict) -> None:
    """Write the training TOML with data paths relative to its new directory."""
    config = deepcopy(document)
    for key in ("raw", "split", "cv"):
        if key in config["data"]:
            config["data"][key] = relpath(source.parent / config["data"][key], path.parent)
    lines = [f"version = {config['version']}", ""]
    for section in ("experiment", "data", "model", "benchmark"):
        lines.append(f"[{section}]")
        lines.extend(
            f"{key} = {json.dumps(value)}"
            for key, value in config[section].items()
            if key != "params"
        )
        lines.append("")
    lines.append("[model.params]")
    lines.extend(f"{key} = {json.dumps(value)}" for key, value in config["model"]["params"].items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tune_catboost(plan_path: Path, output: Path, journal: Path, command: list[str]) -> Path:
    plan = tomllib.loads(plan_path.read_text(encoding="utf-8"))
    trials = plan["trials"]
    timeout = plan["timeout_seconds"]
    if type(trials) is not int or not 10 <= trials <= 15:
        raise ValueError("ML-06 requires a budget of 10–15 trials")
    if type(timeout) is not int or not 0 < timeout <= 600:
        raise ValueError("ML-06 search timeout must be within 600 seconds")

    baseline_path = (plan_path.parent / plan["baseline_config"]).resolve()
    baseline_bytes = baseline_path.read_bytes()
    baseline = load_config(baseline_path, baseline_bytes)
    if baseline.model.factory != CATBOOST_FACTORY or baseline.data.cv is None:
        raise ValueError("ML-06 requires the CatBoost baseline with pinned development CV")

    # An existing output directory may contain trials from an interrupted run.
    output.mkdir(parents=True, exist_ok=False)
    (output / "study.toml").write_bytes(plan_path.read_bytes())
    internal = load_development(replace(baseline.data, cv=None, cv_sha256=None))
    document = tomllib.loads(baseline_bytes.decode())
    document["experiment"].update(
        task="ML-06",
        baseline=f"ML-05 CatBoost ({plan['baseline_run']})",
    )

    study = optuna.create_study(
        study_name="ml-06-catboost",
        direction="maximize",
        storage=f"sqlite:///{(output / 'study.sqlite3').resolve()}",
        sampler=optuna.samplers.TPESampler(
            seed=baseline.experiment.seed, n_startup_trials=plan["startup_trials"]
        ),
    )
    search = plan["search"]
    started = perf_counter()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", *search["depth"]),
            "learning_rate": trial.suggest_float(
                "learning_rate", *search["learning_rate"], log=True
            ),
            "iterations": trial.suggest_categorical("iterations", search["iterations"]),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", *search["l2_leaf_reg"], log=True),
        }
        trial_config = deepcopy(document)
        trial_config["experiment"]["name"] = f"ml-06-trial-{trial.number:02d}"
        trial_config["data"].pop("cv")
        trial_config["data"].pop("cv_sha256")
        trial_config["model"]["params"].update(
            params, early_stopping_rounds=plan["early_stopping_rounds"]
        )
        folder = output / f"trial-{trial.number:02d}"
        folder.mkdir()
        config_path = folder / "config.toml"
        write_config(config_path, baseline_path, trial_config)
        runs = folder / "runs"
        try:
            run_experiment(config_path, journal, runs, command, tuning_data=internal)
        finally:
            if runs.exists():
                for run_dir in runs.iterdir():
                    trial.set_user_attr("mlflow_run_id", run_dir.name)
                    summary_path = run_dir / "summary.json"
                    if summary_path.exists():
                        summary = json.loads(summary_path.read_bytes())
                        for key in ("failure", "quality", "fit_seconds", "latency", "model_bytes"):
                            if key in summary:
                                trial.set_user_attr(key, summary[key])
        trial.set_user_attr("best_tree_count", summary["folds"][0]["tree_count"])
        return summary["quality"]["macro_f1"]

    def snapshot() -> dict:
        return {
            "study": study.study_name,
            "seed": baseline.experiment.seed,
            "sampler": "TPESampler",
            "objective": "fixed grouped validation Macro F1",
            "elapsed_seconds": perf_counter() - started,
            "plan": plan,
            "lineage": internal.lineage,
            "trials": [
                {
                    "number": trial.number,
                    "state": trial.state.name,
                    "params": trial.params,
                    "value": trial.value,
                    "duration_seconds": trial.duration.total_seconds() if trial.duration else None,
                    **trial.user_attrs,
                }
                for trial in study.trials
            ],
        }

    history_path = output / "history.json"
    try:
        study.optimize(objective, n_trials=trials, timeout=timeout, catch=(CatBoostError,))
    finally:
        history = snapshot()
        write_json(history_path, history)
    if not study.get_trials(states=(TrialState.COMPLETE,)):
        raise RuntimeError("no completed CatBoost trials")

    best = study.best_trial
    selected_params = best.params | {"iterations": best.user_attrs["best_tree_count"]}
    history["selection"] = {"trial": best.number, "model_params": selected_params}
    write_json(history_path, history)

    document["experiment"]["name"] = "ml-06-catboost-selected"
    document["model"]["params"].update(selected_params)
    selected_config = output / "selected.toml"
    write_config(selected_config, baseline_path, document)
    result = run_experiment(selected_config, journal, output / "evaluation", command)
    client = tracking_client()
    for path in (history_path, output / "study.toml", output / "study.sqlite3"):
        client.log_artifact(result.name, str(path), "optuna")
    return result

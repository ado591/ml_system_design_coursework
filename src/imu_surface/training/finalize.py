"""Fit the frozen ML-10 candidate and score its pinned holdout once."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from imu_surface.data_contract import CHANNELS, SCHEMA_VERSION, SURFACES
from imu_surface.prepare_data import file_sha256
from imu_surface.training.benchmark import (
    latency_statistics,
    measure_inference,
    peak_rss_bytes,
)
from imu_surface.training.config import Config, load_config
from imu_surface.training.data import (
    Example,
    assignments,
    load_development,
    pinned_json,
    verified_examples,
)
from imu_surface.training.metrics import METRICS_VERSION, classification_metrics
from imu_surface.training.model import (
    Scores,
    load_bundle,
    new_classifier,
    predict_samples,
    save_bundle,
)
from imu_surface.training.tracking import (
    append_journal,
    git_value,
    journal_row,
    log_metrics,
    provenance,
    start_run,
    tracking_client,
    write_json,
)


class Decision(NamedTuple):
    label: str | None
    reason: str | None


def decide(scores: Scores, policy: dict, *, compatible: bool) -> Decision:
    if not compatible:
        return Decision(None, "out_of_domain")
    label = max(scores, key=scores.__getitem__)
    if label in policy["reject_classes"]:
        return Decision(None, "unvalidated_class")
    if scores[label] < policy["min_score"]:
        return Decision(None, "low_confidence")
    return Decision(label, None)


def score(
    examples: tuple[Example, ...],
    probabilities: list[Scores],
    classes: tuple[str, ...],
    policy: dict,
) -> dict:
    truth = [example.surface for example in examples]
    raw = classification_metrics(
        truth, [max(row, key=row.__getitem__) for row in probabilities], classes
    )
    decisions = [decide(row, policy, compatible=True) for row in probabilities]
    counts = Counter(
        (actual, choice.reason or ("correct" if actual == choice.label else "error"))
        for actual, choice in zip(truth, decisions, strict=True)
    )
    by_class = {}
    for label in classes:
        support = raw["per_class"][label]["support"]
        accepted = counts[label, "correct"] + counts[label, "error"]
        by_class[label] = {
            "support": support,
            "accepted": accepted,
            "coverage": accepted / support if support else None,
            "risk": counts[label, "error"] / accepted if accepted else None,
        }
    accepted = sum(row["accepted"] for row in by_class.values())
    return {
        "quality": raw,
        "decisions": {
            "accepted": accepted,
            "coverage": accepted / len(truth),
            "risk": sum(counts[label, "error"] for label in classes) / accepted
            if accepted
            else None,
            "by_true_class": by_class,
            "abstentions": dict(Counter(choice.reason for choice in decisions if choice.reason)),
        },
    }


def samples(examples: tuple[Example, ...] | list[Example], shift: dict | None = None):
    if shift is None:
        return [tuple(enumerate(example.window)) for example in examples]
    factors = tuple(shift["scale"] if channel in shift["channels"] else 1.0 for channel in CHANNELS)
    return [
        tuple(
            (index, tuple(value * factor for value, factor in zip(row, factors, strict=True)))
            for index, row in enumerate(example.window)
        )
        for example in examples
    ]


def prepare(
    config: Config, plan: dict, plan_digest: str, folder: Path, source: Path, run_id: str
) -> None:
    candidate = json.loads((source / plan["candidate_oof_run"] / "summary.json").read_bytes())
    baseline = json.loads((source / plan["baseline_oof_run"] / "summary.json").read_bytes())
    development = load_development(config.data)
    for result, run in (
        (candidate, plan["candidate_oof_run"]),
        (baseline, plan["baseline_oof_run"]),
    ):
        if (
            result["run_id"] != run
            or result["status"] != "FINISHED"
            or result["quality"]["version"] != plan["metrics_version"]
            or any(
                result["data"][key] != development.lineage[key]
                for key in ("data_version", "split_sha256", "cv_sha256", "oof_windows")
            )
        ):
            raise ValueError(f"{run}: incompatible OOF evidence")
    gain = candidate["quality"]["macro_f1"] - baseline["quality"]["macro_f1"]
    if gain < plan["offline_gates"]["development_macro_f1_gain"]:
        raise ValueError("candidate failed development quality gate")
    examples = sorted(
        {entry.series: entry for fold in development.folds for entry in fold.train}.values(),
        key=lambda entry: entry.series,
    )
    if len(examples) != development.lineage["development_windows"]:
        raise ValueError("final fit does not cover the complete development partition")
    model = new_classifier(config.model, config.experiment.seed)
    start = perf_counter()
    model.fit([entry.window for entry in examples], [entry.surface for entry in examples])
    fit_seconds = perf_counter() - start
    size = save_bundle(
        folder / "model", model, config.model, config.experiment.seed, development.classes
    )
    batch = samples(examples[:9])
    write_json(folder / "policy.json", plan["policy"])
    write_json(
        folder / "smoke.json",
        {"windows": batch, "expected": predict_samples(model, batch, development.classes)},
    )
    write_json(
        folder / "candidate.json",
        {
            "version": "careercon-catboost-ml10-v1",
            "fit_run_id": run_id,
            "fit_commit": git_value("rev-parse", "HEAD"),
            "fit_seconds": fit_seconds,
            "fit_feature_seconds": model.fit_feature_seconds,
            "fit_windows": len(examples),
            "fit_groups": len({entry.group for entry in examples}),
            "model_bytes": size,
            "development_macro_f1_gain": gain,
            "data": development.lineage,
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": plan_digest,
            "files": {
                name: file_sha256(folder / name)
                for name in ("model/bundle.json", "model/payload", "policy.json", "smoke.json")
            },
            "uv_lock_sha256": file_sha256(Path("uv.lock")),
        },
    )


def evaluate(
    config: Config, plan: dict, plan_digest: str, folder: Path, receipt: dict, report: dict
) -> None:
    if (
        receipt["protocol_sha256"] != plan_digest
        or receipt["uv_lock_sha256"] != file_sha256(Path("uv.lock"))
        or any(file_sha256(folder / name) != digest for name, digest in receipt["files"].items())
    ):
        raise ValueError("candidate, environment or protocol changed after freeze")
    model, classes = load_bundle(folder / "model")
    smoke = json.loads((folder / "smoke.json").read_bytes())
    reloaded = predict_samples(model, smoke["windows"], classes)
    max_delta = max(
        abs(actual[label] - expected[label])
        for actual, expected in zip(reloaded, smoke["expected"], strict=True)
        for label in classes
    )
    if max_delta > 1e-12 or any(
        max(actual, key=actual.__getitem__) != max(expected, key=expected.__getitem__)
        for actual, expected in zip(reloaded, smoke["expected"], strict=True)
    ):
        raise ValueError("reloaded model failed prediction parity")
    report["reload"] = {"windows": len(reloaded), "max_probability_delta": max_delta}
    manifest = pinned_json(config.data.split, config.data.split_sha256)
    split = assignments(manifest)
    if manifest["data_version"] != receipt["data"]["data_version"]:
        raise ValueError("data version changed after fit")
    holdout = verified_examples(
        config.data.raw, split, manifest["raw_sha256"], frozenset({"holdout"})
    )
    expected = SURFACES - set(plan["policy"]["reject_classes"])
    if set(classes) != SURFACES or {entry.surface for entry in holdout} != expected:
        raise ValueError("holdout coverage or class vocabulary differs from the frozen protocol")
    batch = samples(holdout)
    policy = plan["policy"]
    report.update(score(holdout, predict_samples(model, batch, classes), classes, policy))
    report["holdout_groups"] = len({entry.group for entry in holdout})
    shifted = samples(holdout, plan["shift"])
    report["shift"] = score(holdout, predict_samples(model, shifted, classes), classes, policy)
    loss = report["quality"]["macro_f1"] - report["shift"]["quality"]["macro_f1"]
    report["shift"]["macro_f1_loss"] = loss
    benchmark_batch = batch[: config.benchmark.batch_size]
    timings = []
    measure_inference(
        lambda: [
            decide(row, policy, compatible=True)
            for row in predict_samples(model, benchmark_batch, classes)
        ],
        config.benchmark,
        timings,
    )
    report["latency_ns"] = timings
    report["latency"] = latency_statistics(timings, config.benchmark.batch_size)
    gates = plan["offline_gates"]
    decisions = report["decisions"]
    report["gates"] = {
        "development_gain": receipt["development_macro_f1_gain"]
        >= gates["development_macro_f1_gain"],
        "holdout_quality": report["quality"]["macro_f1"] >= gates["holdout_macro_f1"],
        "coverage": decisions["coverage"] >= gates["min_coverage"],
        "risk": decisions["risk"] is not None and decisions["risk"] <= gates["max_selective_risk"],
        "shift": loss <= gates["max_macro_f1_loss_under_shift"],
        "integrity_and_reload": True,
        "group_isolation_and_class_support": True,
        "controller_approval": bool(plan["controller_approval"]),
    }
    report["admitted"] = all(report["gates"].values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "holdout"))
    parser.add_argument("--folder", type=Path, default=Path("artifacts/ml-10"))
    parser.add_argument("--source", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--receipt-sha256", help="pre-holdout SHA-256 of candidate.json")
    args = parser.parse_args()
    path = Path("configs/training/ml-10-protocol.json")
    content = path.read_bytes()
    plan = json.loads(content)
    plan_digest = sha256(content).hexdigest()
    config_path = path.with_name(plan["candidate_config"])
    config_content = config_path.read_bytes()
    if (
        sha256(config_content).hexdigest() != plan["candidate_config_sha256"]
        or plan["metrics_version"] != METRICS_VERSION
    ):
        raise ValueError("unexpected configuration or metrics version")
    config = load_config(config_path, config_content)
    folder = args.folder
    if args.phase == "prepare":
        folder.mkdir(parents=True)
    else:
        receipt = pinned_json(folder / "candidate.json", args.receipt_sha256)
        (folder / "holdout-attempt").touch(exist_ok=False)

    client = tracking_client()
    run_id = start_run(client).info.run_id
    name = f"ml-10-{args.phase}"
    client.set_tag(run_id, "mlflow.runName", name)
    client.set_tag(run_id, "stage", args.phase)
    client.set_tag(run_id, "task", "ML-10")
    evidence = folder / run_id
    evidence.mkdir()
    info = provenance(["python", "-m", "imu_surface.training.finalize", *sys.argv[1:]])
    info["config"] = json.loads(json.dumps(asdict(config), default=str))
    info["config"]["experiment"].update(name=name, task="ML-10", baseline=plan["baseline_oof_run"])
    info["hardware"]["inference_scope"] += " and apply the frozen refusal policy"
    report = {"run_id": run_id, "status": "FAILED", "folds": []}
    try:
        client.log_param(run_id, "protocol_sha256", plan_digest)
        if args.phase == "prepare":
            prepare(config, plan, plan_digest, folder, args.source, run_id)
            receipt = json.loads((folder / "candidate.json").read_bytes())
        report.update(
            {
                key: receipt[key]
                for key in ("fit_seconds", "fit_feature_seconds", "model_bytes", "data")
            }
        )
        if args.phase == "holdout":
            client.set_tag(run_id, "fit_run_id", receipt["fit_run_id"])
            client.log_param(run_id, "candidate_sha256", args.receipt_sha256)
            evaluate(config, plan, plan_digest, folder, receipt, report)
        else:
            client.log_artifacts(run_id, str(folder / "model"), artifact_path="model")
            for name in ("policy.json", "smoke.json"):
                client.log_artifact(run_id, str(folder / name))
        report["status"] = "FINISHED"
    except (Exception, KeyboardInterrupt) as error:
        report["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["peak_rss_bytes"] = peak_rss_bytes()
        (evidence / "protocol.json").write_bytes(content)
        (evidence / "config.toml").write_bytes(config_content)
        write_json(evidence / "provenance.json", info)
        write_json(evidence / "summary.json", report)
        try:
            if (folder / "candidate.json").is_file():
                client.log_artifact(run_id, str(folder / "candidate.json"))
            if "quality" in report:
                for key, value in report["quality"].items():
                    if key in {"accuracy", "macro_f1"}:
                        client.log_metric(run_id, f"holdout/{key}", value)
            else:
                log_metrics(client, run_id, report)
            client.log_artifacts(run_id, str(evidence))
        except Exception as error:
            report["status"] = "FAILED"
            report.setdefault("failure", f"evidence publication failed: {error}")
            write_json(evidence / "summary.json", report)
            raise
        finally:
            append_journal(Path("EXPERIMENTS.md"), journal_row(run_id, report, info))
            client.set_terminated(run_id, report["status"])
            print(f"{run_id} {report['status']} {evidence}", flush=True)


if __name__ == "__main__":
    main()

"""Multiclass scoring as specified by ARC-01."""

from collections import Counter
from collections.abc import Sequence

METRICS_VERSION = "arc-01-multiclass-v1"


def classification_metrics(
    truth: Sequence[str], predictions: Sequence[str], classes: tuple[str, ...]
) -> dict:
    if not truth or len(truth) != len(predictions):
        raise ValueError("scoring requires equally sized, non-empty truth and predictions")
    if len(set(classes)) != len(classes) or (set(truth) | set(predictions)) - set(classes):
        raise ValueError("invalid class vocabulary for scoring")

    counts = Counter(zip(truth, predictions, strict=True))
    support = Counter(truth)
    published = Counter(predictions)
    by_class = {}
    for label in classes:
        correct = counts[label, label]
        actual = support[label]
        predicted = published[label]
        by_class[label] = {
            "precision": correct / predicted if predicted else None,
            "recall": correct / actual if actual else None,
            "f1": 2 * correct / (actual + predicted) if actual else None,
            "support": actual,
            "predicted": predicted,
        }

    scored = [values["f1"] for values in by_class.values() if values["support"]]
    return {
        "version": METRICS_VERSION,
        "windows": len(truth),
        "accuracy": sum(counts[label, label] for label in classes) / len(truth),
        "macro_f1": sum(scored) / len(scored),
        "classes_with_support": len(scored),
        "per_class": by_class,
        "confusion_matrix": {
            actual: {predicted: counts[actual, predicted] for predicted in classes}
            for actual in classes
        },
    }

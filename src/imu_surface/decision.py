"""Shared abstention policy for offline evaluation and online inference."""

from typing import NamedTuple

from imu_surface.training.model import Scores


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

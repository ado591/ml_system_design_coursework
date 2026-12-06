"""Deterministic, group-disjoint partitions of the labelled source."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from imu_surface.data_contract import DataContractError

SPLIT_VERSION = "group-split-v1"
SPLIT_SEED = 42
CANDIDATES = 4096
PARTITIONS = ("train", "validation", "holdout")
TARGET_FRACTIONS = (0.6, 0.2, 0.2)


@dataclass(frozen=True)
class Label:
    group_id: int
    surface: str


def assign_groups(labels: dict[int, Label]) -> dict[int, str]:
    by_group = defaultdict(Counter)
    for label in labels.values():
        by_group[label.group_id][label.surface] += 1
    groups = sorted(by_group)
    total = Counter(label.surface for label in labels.values())
    if len(groups) < len(PARTITIONS):
        raise DataContractError("at least three distinct labelled groups are required")
    scarce = sorted(
        surface
        for surface in total
        if sum(surface in counts for counts in by_group.values()) < len(PARTITIONS)
    )
    if scarce:
        raise DataContractError(f"classes occur in fewer than three groups: {', '.join(scarce)}")

    # Round up the two 20% slices in group counts. Score candidates by windows
    # because recording sessions can have very different lengths.
    slice_size = (len(groups) + 4) // 5
    rng = Random(SPLIT_SEED)
    best = None
    best_score = float("inf")
    for _ in range(CANDIDATES):
        rng.shuffle(groups)
        validation = groups[:slice_size]
        holdout = groups[slice_size : 2 * slice_size]
        train = groups[2 * slice_size :]
        slices = (train, validation, holdout)
        counts = [Counter() for _ in PARTITIONS]
        for group_slice, tally in zip(slices, counts, strict=True):
            for group in group_slice:
                tally.update(by_group[group])
        if any(tally.keys() != total.keys() for tally in counts):
            continue
        score = sum(
            abs(tally.total() / len(labels) - fraction)
            + sum(abs(tally[surface] / total[surface] - fraction) for surface in sorted(total))
            / len(total)
            for tally, fraction in zip(counts, TARGET_FRACTIONS, strict=True)
        )
        if score < best_score:
            best_score = score
            best = {
                group: partition
                for partition, group_slice in zip(PARTITIONS, slices, strict=True)
                for group in group_slice
            }
    if best is None:
        raise DataContractError(
            f"{CANDIDATES} seeded candidates yielded no split with every class in each partition"
        )
    return best

from dataclasses import dataclass

import pytest

from imu_surface.training.ensemble import SoftVoting
from imu_surface.training.evaluate_ensemble import read_oof
from imu_surface.training.model import predict
from imu_surface.training.runner import write_oof

CLASSES = ("carpet", "concrete")


@dataclass(frozen=True)
class FixedModel:
    scores: dict[str, float]

    def predict_proba(self, windows):
        return [self.scores] * len(windows)


def test_soft_voting_aligns_fitted_classes_and_preserves_batch_order():
    tabular = FixedModel({"concrete": 0.8, "carpet": 0.2})
    temporal = FixedModel({"carpet": 1.0})
    model = SoftVoting(tabular, temporal, CLASSES)
    result = predict(model, [(), ()], CLASSES)
    assert result == [{"carpet": 0.6, "concrete": 0.4}] * 2
    assert tuple(result[0]) == CLASSES


@pytest.fixture
def saved_oof(tmp_path):
    path = tmp_path / "oof.csv"
    row = {
        "fold": "cv-2",
        "series_id": 9,
        "group_id": 4,
        "surface": "carpet",
        "prediction": "concrete",
        "p:carpet": 0.2,
        "p:concrete": 0.8,
    }
    write_oof(path, [row], CLASSES)
    return path, row


def test_oof_validates_against_pinned_assignments(saved_oof):
    path, row = saved_oof
    assert read_oof(path, CLASSES, {9: ("cv-2", 4, "carpet")}) == {9: row}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"fold": "cv-1"}, "mismatched OOF assignment"),
        ({"group_id": 5}, "mismatched OOF assignment"),
        ({"series_id": 1}, "mismatched OOF assignment"),
        ({"surface": "concrete"}, "mismatched OOF assignment"),
        ({"p:concrete": float("nan")}, "invalid OOF probabilities"),
    ],
)
def test_oof_rejects_mismatched_metadata_or_scores(saved_oof, change, error):
    path, row = saved_oof
    write_oof(path, [row | change], CLASSES)
    with pytest.raises(ValueError, match=error):
        read_oof(path, CLASSES, {9: ("cv-2", 4, "carpet")})


def test_oof_rejects_changed_class_order(saved_oof):
    path, _ = saved_oof
    with pytest.raises(ValueError, match="class order differ"):
        read_oof(path, CLASSES[::-1], {9: ("cv-2", 4, "carpet")})


def test_oof_rejects_duplicate_and_missing_windows(saved_oof):
    path, row = saved_oof
    assignments = {9: ("cv-2", 4, "carpet"), 10: ("cv-3", 5, "concrete")}
    with pytest.raises(ValueError, match="incomplete OOF coverage"):
        read_oof(path, CLASSES, assignments)
    write_oof(path, [row, row], CLASSES)
    with pytest.raises(ValueError, match="duplicate or mismatched"):
        read_oof(path, CLASSES, assignments)

from imu_surface.training.data import Example
from imu_surface.training.finalize import Decision, decide, score

POLICY = {"reject_classes": ["hard_tiles"], "min_score": 0.5}


def test_frozen_refusal_priority_and_boundary():
    scores = {"concrete": 0.4, "hard_tiles": 0.45, "wood": 0.15}
    assert decide(scores, POLICY, compatible=False) == Decision(None, "out_of_domain")
    assert decide(scores, POLICY, compatible=True) == Decision(None, "unvalidated_class")
    assert decide({"concrete": 0.45, "wood": 0.4}, POLICY, compatible=True) == Decision(
        None, "low_confidence"
    )
    assert decide({"concrete": 0.5, "wood": 0.5}, POLICY, compatible=True) == Decision(
        "concrete", None
    )


def test_abstention_does_not_change_raw_confusion_or_macro_f1():
    examples = tuple(
        Example(index, index, "concrete" if index == 0 else "wood", ()) for index in range(3)
    )
    probabilities = [
        {"concrete": 0.9, "hard_tiles": 0.05, "wood": 0.05},
        {"concrete": 0.6, "hard_tiles": 0.0, "wood": 0.4},
        {"concrete": 0.4, "hard_tiles": 0.15, "wood": 0.45},
    ]
    report = score(examples, probabilities, ("concrete", "hard_tiles", "wood"), POLICY)
    assert report["quality"]["accuracy"] == 2 / 3
    assert report["quality"]["confusion_matrix"]["wood"]["wood"] == 1
    assert report["quality"]["per_class"]["hard_tiles"]["f1"] is None
    assert report["decisions"]["risk"] == 0.5
    assert report["decisions"]["coverage"] == 2 / 3
    assert report["decisions"]["abstentions"] == {"low_confidence": 1}


def test_risk_is_undefined_when_all_windows_are_rejected():
    examples = (Example(0, 0, "wood", ()),)
    probabilities = [{"concrete": 0.2, "hard_tiles": 0.6, "wood": 0.2}]
    report = score(examples, probabilities, ("concrete", "hard_tiles", "wood"), POLICY)
    assert report["decisions"]["coverage"] == 0
    assert report["decisions"]["risk"] is None

from imu_surface.data_contract import CHANNELS, WINDOW_SIZE
from imu_surface.training.config import ModelConfig
from imu_surface.training.model import load_bundle, new_classifier, predict, save_bundle

CONFIG = ModelConfig(
    "imu_surface.training.dummy:make_model",
    {"strategy": "most_frequent"},
)
CLASSES = ("carpet", "concrete", "wood")
SEED = 42


def window(value):
    return ((value,) * len(CHANNELS),) * WINDOW_SIZE


def test_dummy_uses_each_training_majority_and_ignores_sensor_values():
    train = [window(1.0), window(2.0), window(3.0)]
    validation = [window(-10.0), window(100.0)]
    first = new_classifier(CONFIG, SEED)
    first.fit(train, ["concrete", "concrete", "carpet"])
    second = new_classifier(CONFIG, SEED)
    second.fit(train, ["concrete", "carpet", "carpet"])

    assert (
        predict(first, validation, CLASSES) == [{"carpet": 0.0, "concrete": 1.0, "wood": 0.0}] * 2
    )
    assert (
        predict(second, validation, CLASSES) == [{"carpet": 1.0, "concrete": 0.0, "wood": 0.0}] * 2
    )


def test_dummy_bundle_preserves_predictions_including_single_training_class(tmp_path):
    sample = window(0.5)
    model = new_classifier(CONFIG, SEED)
    model.fit([sample], ["wood"])
    bundle = tmp_path / "model"

    assert save_bundle(bundle, model, CONFIG, SEED, CLASSES) > 0
    restored, classes = load_bundle(bundle)
    assert classes == CLASSES
    assert predict(restored, [sample], classes) == [{"carpet": 0.0, "concrete": 0.0, "wood": 1.0}]

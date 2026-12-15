"""Run HTTP smoke tests against a container using a frozen artifact or CI fixture."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from replay_imu import request_body, send_window

from imu_surface.data_contract import CHANNELS, WINDOW_SIZE
from imu_surface.decision import decide
from imu_surface.serving.artifact import Settings, load_pipeline
from imu_surface.training.model import predict_samples

TOLERANCE = 1e-12


def check_error(call, status, reason=None):
    try:
        call()
    except HTTPError as error:
        with error:
            body = json.load(error)
            assert error.code == status, (error.code, body)
            if reason:
                assert body["reason"] == reason, body
        return
    raise AssertionError(f"expected HTTP {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/ml-10"))
    parser.add_argument("--not-ready", action="store_true")
    args = parser.parse_args()

    def get(path):
        with urlopen(f"{args.url}{path}", timeout=3) as response:
            return response.read()

    assert json.loads(get("/health")) == {"status": "ok"}
    if args.not_ready:
        check_error(lambda: get("/ready"), 503)
        check_error(lambda: get("/model/info"), 503, "not_ready")
        body = request_body((index, [0.0] * len(CHANNELS)) for index in range(WINDOW_SIZE))
        check_error(lambda: send_window(args.url, body), 503, "not_ready")
        print("Health 200, readiness, model info and predict 503")
        return

    manifest = json.loads((args.artifact / "candidate.json").read_bytes())
    # Trust comes from release settings, never from recomputing a digest of a mounted manifest.
    config = Settings.from_env()
    offline = load_pipeline(
        Settings(
            directory=args.artifact,
            version=config.version,
            digest=config.digest,
            fit_run_id=config.fit_run_id,
            mode=config.mode,
            registry_version=config.registry_version,
        )
    )
    info = json.loads(get("/model/info"))
    assert info == offline.info.model_dump(mode="json")
    assert json.loads(get("/ready")) == {
        "ready": True,
        "mode": config.mode,
        "model_version": manifest["version"],
    }

    smoke = json.loads((args.artifact / "smoke.json").read_bytes())
    offline_scores = predict_samples(offline.model, smoke["windows"], offline.info.classes)
    maximum = 0.0
    outcomes = set()
    for window, actual, expected in zip(
        smoke["windows"], offline_scores, smoke["expected"], strict=True
    ):
        result = send_window(args.url, request_body(reversed(window)))
        online = result["probabilities"]
        assert online.keys() == actual.keys() == expected.keys()
        scores = [online, actual, expected]
        assert len({max(row, key=row.__getitem__) for row in scores}) == 1
        maximum = max(
            maximum,
            *(abs(row[label] - expected[label]) for row in scores[:2] for label in expected),
        )
        assert maximum <= TOLERANCE
        decision = decide(actual, offline.policy.model_dump(), compatible=True)
        assert result["status"] == ("predicted" if decision.label else "abstained")
        assert result["surface"] == decision.label
        assert result["reason"] == decision.reason
        assert abs(result["confidence"] - max(actual.values())) <= TOLERANCE
        assert result["model_version"] == manifest["version"]
        assert result["schema_version"] == "imu-window-v1"
        assert result["mode"] == config.mode
        outcomes.add(result["reason"] or result["status"])

    window = smoke["windows"][0]
    check_error(lambda: send_window(args.url, request_body(window[:-1])), 422, "invalid_input")
    check_error(
        lambda: send_window(args.url, request_body(window) | {"extra": "x" * 65536}),
        413,
        "body_too_large",
    )
    result = send_window(args.url, request_body(window, compatible=False))
    assert result["status"] == "abstained" and result["reason"] == "out_of_domain"
    assert result["surface"] is result["confidence"] is result["probabilities"] is None
    metrics = get("/metrics")
    assert b"imu_model_ready 1.0" in metrics
    assert b"imu_predict_request_duration_seconds_count" in metrics
    assert b"imu_predictions_total" in metrics
    print(
        json.dumps(
            {
                "version": manifest["version"],
                "mode": config.mode,
                "windows": len(offline_scores),
                "max_probability_delta": maximum,
                "outcomes": sorted(outcomes | {"out_of_domain"}),
                "invalid_input_http": 422,
                "oversized_body_http": 413,
            }
        )
    )


if __name__ == "__main__":
    main()

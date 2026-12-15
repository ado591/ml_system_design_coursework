import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from fastapi.testclient import TestClient

from imu_surface.data_contract import CHANNELS, SCHEMA_VERSION
from imu_surface.decision import decide
from imu_surface.prepare_data import file_sha256, json_bytes
from imu_surface.serving import app as serving
from imu_surface.serving.artifact import FILES, REJECTED_RUN, REJECTED_VERSION
from imu_surface.training.model import load_bundle, predict_samples
from tests.serving_fixture import build_fixture, write_manifest


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    return build_fixture(tmp_path_factory.mktemp("serving-model"))


@pytest.fixture
def body(settings):
    window = json.loads((settings.directory / "smoke.json").read_bytes())["windows"][0]
    return {
        "schema_version": SCHEMA_VERSION,
        "channels": list(CHANNELS),
        "source_compatible": True,
        "measurements": [
            {"measurement_number": index, "values": values} for index, values in reversed(window)
        ],
    }


def test_bundle_reload_and_http_parity(settings, body, monkeypatch):
    load = serving.load_pipeline
    loads = []

    def spy(config):
        loads.append(config)
        return load(config)

    monkeypatch.setattr(serving, "load_pipeline", spy)
    model, classes = load_bundle(settings.directory / "model")
    smoke = json.loads((settings.directory / "smoke.json").read_bytes())
    policy = json.loads((settings.directory / "policy.json").read_bytes())
    (expected,) = predict_samples(model, [smoke["windows"][0]], classes)
    decision = decide(expected, policy, compatible=True)
    with TestClient(serving.create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {
            "ready": True,
            "mode": "evaluation",
            "model_version": settings.version,
        }
        info = client.get("/model/info").json()
        assert info["manifest_sha256"] == settings.digest
        assert info["transform_version"] == "imu-extended-v1"
        assert info["channels"] == list(CHANNELS)
        request_ids = set()
        for _ in range(2):
            reply = client.post("/predict", json=body)
            assert reply.status_code == 200
            request_ids.add(reply.headers["x-request-id"])
            result = reply.json()
            assert result["probabilities"] == pytest.approx(expected, abs=1e-12)
            assert result["confidence"] == pytest.approx(max(expected.values()), abs=1e-12)
            assert result["surface"] == decision.label
            assert result["reason"] == decision.reason
            assert result["model_version"] == settings.version
            assert result["schema_version"] == SCHEMA_VERSION
            assert result["mode"] == "evaluation"
        assert len(request_ids) == 2
        assert "imu_model_ready 1.0" in client.get("/metrics").text
    assert loads == [settings]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "imu-window-v2"),
        ("channels", list(reversed(CHANNELS))),
        ("measurements", []),
        ("source_compatible", "true"),
        ("series_id", 0),
    ],
)
def test_invalid_window_metadata(settings, body, field, value):
    body[field] = value
    with TestClient(serving.create_app(settings)) as client:
        response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["status"] == response.json()["reason"] == "invalid_input"
    assert response.json()["model_version"] == settings.version


@pytest.mark.parametrize(
    "value", ['"1.0"', "true", "null", "NaN", "Infinity", "-Infinity", "1e999", "1" + "0" * 400]
)
def test_invalid_sensor_values(settings, body, value):
    body["measurements"][0]["values"][0] = "REPLACE"
    payload = json.dumps(body).replace('"REPLACE"', value)
    with TestClient(serving.create_app(settings)) as client:
        result = client.post(
            "/predict", content=payload, headers={"content-type": "application/json"}
        )
    assert result.status_code == 422
    assert result.json()["reason"] == "invalid_input"


@pytest.mark.parametrize("mutation", ["width", "duplicate", "index_string", "index_range"])
def test_invalid_measurements(settings, body, mutation):
    row, second, *_ = body["measurements"]
    if mutation == "width":
        row["values"].pop()
    elif mutation == "duplicate":
        row["measurement_number"] = second["measurement_number"]
    elif mutation == "index_string":
        row["measurement_number"] = "127"
    else:
        row["measurement_number"] = 128
    with TestClient(serving.create_app(settings)) as client:
        response = client.post("/predict", json=body)
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("scores", "compatible", "status", "reason"),
    [
        ({"carpet": 0.5, "wood": 0.5}, True, "predicted", None),
        ({"hard_tiles": 0.4, "wood": 0.35, "carpet": 0.25}, True, "abstained", "unvalidated_class"),
        ({"wood": 0.49, "carpet": 0.26, "concrete": 0.25}, True, "abstained", "low_confidence"),
        (None, False, "abstained", "out_of_domain"),
    ],
)
def test_outcomes(settings, body, monkeypatch, scores, compatible, status, reason):
    from imu_surface.serving import artifact

    def fake_predict(*args):
        assert scores is not None, "incompatible sources must skip preprocessing and inference"
        return [scores]

    monkeypatch.setattr(artifact, "predict_samples", fake_predict)
    body["source_compatible"] = compatible
    with TestClient(serving.create_app(settings)) as client:
        result = client.post("/predict", json=body).json()
    assert result["status"] == status
    assert result["reason"] == reason
    assert result["surface"] == ("carpet" if status == "predicted" else None)
    assert result["confidence"] == (max(scores.values()) if scores else None)


@pytest.mark.parametrize("failure", ["missing", "hash", "version", "run", "registry", "rejected"])
def test_unready(settings, body, tmp_path, failure):
    overrides = {
        "missing": {"directory": tmp_path},
        "hash": {"digest": "1" * 64},
        "version": {"version": "wrong"},
        "run": {"fit_run_id": "1" * 32},
        "registry": {"mode": "production"},
        "rejected": {
            "mode": "production",
            "registry_version": "1",
            "version": REJECTED_VERSION,
            "fit_run_id": REJECTED_RUN,
        },
    }
    with TestClient(serving.create_app(replace(settings, **overrides[failure]))) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/model/info").json()["reason"] == "not_ready"
        assert client.post("/predict", json=body).json()["reason"] == "not_ready"


@pytest.mark.parametrize("file", FILES)
def test_tampering_is_rejected_before_factory(settings, tmp_path, monkeypatch, file):
    from shutil import copytree

    from imu_surface.serving import artifact

    def fail(*args):
        pytest.fail("unverified artifact reached the model loader")

    monkeypatch.setattr(artifact, "load_bundle", fail)
    copytree(settings.directory, tmp_path, dirs_exist_ok=True)
    with (tmp_path / file).open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        artifact.load_pipeline(replace(settings, directory=tmp_path))


def test_incompatible_transform_is_rejected_even_with_matching_hashes(settings, tmp_path):
    from shutil import copytree

    from imu_surface.serving.artifact import load_pipeline

    copytree(settings.directory, tmp_path, dirs_exist_ok=True)
    bundle_path = tmp_path / "model" / "bundle.json"
    bundle = json.loads(bundle_path.read_bytes())
    bundle["transform_version"] = "imu-extended-v2"
    bundle_path.write_bytes(json_bytes(bundle))
    write_manifest(tmp_path)
    with pytest.raises(ValueError, match="incompatible bundle"):
        load_pipeline(
            replace(settings, directory=tmp_path, digest=file_sha256(tmp_path / "candidate.json"))
        )


def test_body_limit_and_json_media_type(settings):
    def chunks():
        yield b"x" * serving.MAX_BODY_BYTES
        yield b"x"

    with TestClient(serving.create_app(settings)) as client:
        response = client.post(
            "/predict", content=chunks(), headers={"content-type": "application/json"}
        )
        assert response.status_code == 413
        assert response.json()["reason"] == "body_too_large"
        assert client.post("/predict", content=b"{}").status_code == 415
        invalid = client.post(
            "/predict", content=b"{", headers={"content-type": "application/json"}
        )
        assert invalid.status_code == 422
        bad_encoding = client.post(
            "/predict", content=b"\xff", headers={"content-type": "application/json"}
        )
        assert bad_encoding.json()["reason"] == "invalid_input"


def test_body_timeout(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setattr(serving, "BODY_TIMEOUT_SECONDS", 0.001)
    messages = []

    async def receive():
        await asyncio.sleep(0.03)
        return {"type": "http.request", "body": b"{}"}

    async def send(message):
        messages.append(message)

    async def downstream(*args):
        pytest.fail("timed out request reached FastAPI")

    from prometheus_client import CollectorRegistry, Histogram

    latency = Histogram("test_latency", "Test latency", ["status"], registry=CollectorRegistry())
    application = serving.PredictionBody(downstream, latency=latency)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/predict",
        "headers": [(b"content-type", b"application/json")],
        "app": SimpleNamespace(state=SimpleNamespace(pipeline=None)),
    }
    asyncio.run(application(scope, receive, send))
    assert messages[0]["status"] == 408
    assert json.loads(messages[1]["body"])["reason"] == "body_timeout"


def test_inference_timeout_keeps_worker_slot(settings, body, monkeypatch):
    infer = serving.load_pipeline(settings).predict
    started, release = Event(), Event()

    def blocked(window):
        started.set()
        if not release.wait(5):
            raise RuntimeError("test failed to release inference")
        return infer(window)

    from imu_surface.serving.artifact import Pipeline

    monkeypatch.setattr(Pipeline, "predict", lambda self, window: blocked(window))
    monkeypatch.setattr(serving, "INFERENCE_TIMEOUT_SECONDS", 0.05)
    with TestClient(serving.create_app(settings)) as client, ThreadPoolExecutor() as caller:
        pending = caller.submit(client.post, "/predict", json=body)
        try:
            assert started.wait(3)
            assert client.get("/health").status_code == 200
            assert pending.result(timeout=3).status_code == 504
            assert client.post("/predict", json=body).json()["reason"] == "overloaded"
        finally:
            release.set()

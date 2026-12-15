"""Load a pinned model snapshot and run the training-time inference pipeline."""

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict

from imu_surface.data_contract import SCHEMA_VERSION, SURFACES
from imu_surface.decision import decide
from imu_surface.serving.schemas import (
    Mode,
    ModelInfo,
    PredictionRequest,
    PredictionResponse,
    Probability,
)
from imu_surface.training.config import require_digest
from imu_surface.training.extended_features import FEATURE_VERSION
from imu_surface.training.model import BUNDLE_VERSION, Predictor, load_bundle, predict_samples

REJECTED_VERSION = "careercon-catboost-ml10-v1"
REJECTED_RUN = "4936f4f179ed43c0a810d862961eea0f"
FILES = ("model/bundle.json", "model/payload", "policy.json", "smoke.json")
FACTORY = "imu_surface.training.catboost:make_model"
POLICY_VERSION = "careercon-abstention-v1"


@dataclass(frozen=True)
class Settings:
    directory: Path
    version: str = ""
    digest: str = ""
    fit_run_id: str = ""
    mode: Mode = "production"
    registry_version: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            directory=Path(os.environ.get("IMU_ARTIFACT_DIR", "/model")),
            version=os.environ.get("IMU_MODEL_VERSION", ""),
            digest=os.environ.get("IMU_MODEL_SHA256", ""),
            fit_run_id=os.environ.get("IMU_MODEL_RUN_ID", ""),
            mode="evaluation" if os.environ.get("IMU_EVALUATION_MODE") == "1" else "production",
            registry_version=os.environ.get("IMU_REGISTRY_VERSION", ""),
        )

    def admitted_registry_version(self) -> int | None:
        require_digest(self.digest)
        if not self.version or not re.fullmatch(r"[a-f0-9]{32}", self.fit_run_id):
            raise ValueError("model version and fit run must be pinned")
        if self.mode == "evaluation":
            if self.registry_version:
                raise ValueError("evaluation mode cannot set a Registry version")
            return None
        if (
            not re.fullmatch(r"[1-9][0-9]*", self.registry_version)
            or self.version == REJECTED_VERSION
            or self.fit_run_id == REJECTED_RUN
        ):
            raise ValueError("no admitted production model pinned")
        return int(self.registry_version)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    min_score: Probability
    reject_classes: list[str]


@dataclass(frozen=True)
class Pipeline:
    model: Predictor
    policy: Policy
    info: ModelInfo

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if not request.source_compatible:
            return PredictionResponse(
                status="abstained",
                reason="out_of_domain",
                surface=None,
                confidence=None,
                probabilities=None,
                model_version=self.info.model_version,
                mode=self.info.mode,
            )
        (scores,) = predict_samples(self.model, [request.indexed_samples()], self.info.classes)
        decision = decide(scores, self.policy.model_dump(), compatible=True)
        return PredictionResponse(
            status="predicted" if decision.label is not None else "abstained",
            surface=decision.label,
            confidence=max(scores.values()),
            probabilities=dict(scores),
            reason=decision.reason,
            model_version=self.info.model_version,
            mode=self.info.mode,
        )


def checked_bytes(path: Path, expected_digest: str) -> bytes:
    require_digest(expected_digest)
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return content


def load_pipeline(settings: Settings) -> Pipeline:
    registry_version = settings.admitted_registry_version()
    manifest = json.loads(checked_bytes(settings.directory / "candidate.json", settings.digest))
    if (
        manifest["version"] != settings.version
        or manifest["fit_run_id"] != settings.fit_run_id
        or manifest["schema_version"] != SCHEMA_VERSION
        or manifest["files"].keys() != set(FILES)
    ):
        raise ValueError("unexpected model manifest")
    contents = {
        name: checked_bytes(settings.directory / name, manifest["files"][name]) for name in FILES
    }
    bundle = json.loads(contents["model/bundle.json"])
    classes = tuple(bundle["classes"])
    if (
        bundle["bundle_version"] != BUNDLE_VERSION
        or bundle["schema_version"] != SCHEMA_VERSION
        or bundle["transform_version"] != FEATURE_VERSION
        or bundle["factory"] != FACTORY
        or bundle["payload_sha256"] != manifest["files"]["model/payload"]
        or len(classes) != len(SURFACES)
        or set(classes) != SURFACES
    ):
        raise ValueError("incompatible bundle")
    policy = Policy.model_validate_json(contents["policy.json"])
    if policy.version != POLICY_VERSION or set(policy.reject_classes) - SURFACES:
        raise ValueError("incompatible decision policy")

    # Load the verified bytes, even if the source mount changes after verification.
    with TemporaryDirectory(prefix="imu-model-") as temp:
        model_dir = Path(temp)
        for name in ("bundle.json", "payload"):
            (model_dir / name).write_bytes(contents[f"model/{name}"])
        model, _ = load_bundle(model_dir)

    return Pipeline(
        model=model,
        policy=policy,
        info=ModelInfo(
            model_version=settings.version,
            manifest_sha256=settings.digest,
            registry_version=registry_version,
            fit_run_id=settings.fit_run_id,
            mode=settings.mode,
            transform_version=FEATURE_VERSION,
            policy_version=policy.version,
            classes=classes,
        ),
    )

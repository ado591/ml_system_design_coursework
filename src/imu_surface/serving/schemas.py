"""HTTP contract for one indexed IMU window."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from imu_surface.data_contract import CHANNELS, SCHEMA_VERSION, WINDOW_SIZE
from imu_surface.training.windows import Samples

SchemaVersion = Literal["imu-window-v1"]
Mode = Literal["evaluation", "production"]
Probability = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=1)]
SensorValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Abstention = Literal["out_of_domain", "unvalidated_class", "low_confidence"]
ErrorCode = Literal[
    "invalid_input",
    "body_timeout",
    "body_too_large",
    "unsupported_media_type",
    "not_ready",
    "overloaded",
    "inference_timeout",
    "model_error",
]


class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measurement_number: Annotated[int, Field(strict=True, ge=0, lt=WINDOW_SIZE)]
    values: Annotated[list[SensorValue], Field(min_length=len(CHANNELS), max_length=len(CHANNELS))]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: SchemaVersion
    channels: Annotated[list[str], Field(min_length=len(CHANNELS), max_length=len(CHANNELS))]
    source_compatible: Annotated[bool, Field(strict=True)]
    measurements: Annotated[
        list[Measurement], Field(min_length=WINDOW_SIZE, max_length=WINDOW_SIZE)
    ]

    @model_validator(mode="after")
    def check_layout(self) -> "PredictionRequest":
        if tuple(self.channels) != CHANNELS:
            raise ValueError("channels must match the order defined by imu-window-v1")
        if len({row.measurement_number for row in self.measurements}) != WINDOW_SIZE:
            raise ValueError("measurement_number must occur exactly once for each index")
        return self

    def indexed_samples(self) -> Samples:
        return [(row.measurement_number, row.values) for row in self.measurements]


class PredictionResponse(BaseModel):
    status: Literal["predicted", "abstained"]
    surface: str | None
    confidence: Probability | None
    probabilities: dict[str, Probability] | None
    reason: Abstention | None
    model_version: str
    schema_version: SchemaVersion = SCHEMA_VERSION
    mode: Mode


class ErrorResponse(BaseModel):
    status: Literal["invalid_input", "error"]
    reason: ErrorCode
    schema_version: SchemaVersion = SCHEMA_VERSION
    model_version: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    ready: bool
    mode: Mode
    model_version: str | None


class ModelInfo(BaseModel):
    model_version: str
    manifest_sha256: str
    registry_version: int | None
    fit_run_id: str
    schema_version: SchemaVersion = SCHEMA_VERSION
    mode: Mode
    transform_version: str
    policy_version: str
    classes: tuple[str, ...]
    channels: tuple[str, ...] = CHANNELS
    window_size: int = WINDOW_SIZE

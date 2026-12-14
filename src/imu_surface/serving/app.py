"""One-window FastAPI service with bounded request reading and inference."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from imu_surface.serving.artifact import Settings, load_pipeline
from imu_surface.serving.schemas import (
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    PredictionRequest,
    PredictionResponse,
    ReadinessResponse,
)

LOGGER = logging.getLogger(__name__)
MAX_BODY_BYTES = 64 * 1024
BODY_TIMEOUT_SECONDS = 2.0
INFERENCE_TIMEOUT_SECONDS = 0.250
ERRORS = {
    408: "Deadline for reading the request body expired",
    413: "Request body exceeds 64 KiB",
    415: "Expected uncompressed application/json",
    422: "Invalid IMU window",
    500: "Inference failed",
    503: "Model unavailable or replica busy",
    504: "Inference deadline expired",
}


def error_response(status: int, reason: ErrorCode, version: str | None) -> JSONResponse:
    error = ErrorResponse(
        status="invalid_input" if status == 422 else "error",
        reason=reason,
        model_version=version,
    )
    return JSONResponse(error.model_dump(), status_code=status)


class PredictionBody:
    """Bound and time the full upload before FastAPI decodes JSON."""

    def __init__(self, app: ASGIApp, *, latency: Histogram):
        self.app = app
        self.latency = latency

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/predict":
            await self.app(scope, receive, send)
            return
        started = perf_counter()
        request_id = str(uuid4())

        async def measured_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["x-request-id"] = request_id
                self.latency.labels(status=message["status"]).observe(perf_counter() - started)
            await send(message)

        pipeline = scope["app"].state.pipeline
        version = pipeline.info.model_version if pipeline else None
        headers = Headers(scope=scope)
        media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if (
            media_type != "application/json"
            or headers.get("content-encoding", "identity") != "identity"
        ):
            reply = error_response(415, "unsupported_media_type", version)
            await reply(scope, receive, measured_send)
            return

        body = bytearray()
        try:
            async with asyncio.timeout(BODY_TIMEOUT_SECONDS):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > MAX_BODY_BYTES:
                        reply = error_response(413, "body_too_large", version)
                        await reply(scope, receive, measured_send)
                        return
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            reply = error_response(408, "body_timeout", version)
            await reply(scope, receive, measured_send)
            return

        async def replay() -> Message:
            nonlocal body
            if body is None:
                return await receive()
            content = bytes(body)
            body = None
            return {"type": "http.request", "body": content}

        await self.app(scope, replay, measured_send)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = CollectorRegistry()
    latency = Histogram(
        "imu_predict_request_duration_seconds",
        "Time from request entry to response start",
        ["status"],
        registry=registry,
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 3),
    )
    decisions = Counter(
        "imu_predictions_total",
        "Inference outcomes by status and reason",
        ["status", "reason"],
        registry=registry,
    )
    ready_metric = Gauge("imu_model_ready", "Verified model loaded", registry=registry)
    busy_metric = Gauge("imu_inference_busy", "Worker occupied", registry=registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = None
        app.state.job = None
        try:
            app.state.pipeline = load_pipeline(settings)
        except Exception:
            LOGGER.exception("Model initialization failed")
        ready_metric.set(int(app.state.pipeline is not None))
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imu-inference")
        try:
            app.state.worker = worker
            yield
        finally:
            ready_metric.set(0)
            worker.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="IMU Surface", version="1", lifespan=lifespan, redirect_slashes=False)
    app.add_middleware(PredictionBody, latency=latency)

    def active_version() -> str | None:
        pipeline = app.state.pipeline
        return pipeline.info.model_version if pipeline else None

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError) -> JSONResponse:
        return error_response(422, "invalid_input", active_version())

    @app.exception_handler(400)
    async def invalid_body(request: Request, error: Exception) -> JSONResponse:
        return error_response(422, "invalid_input", active_version())

    @app.get("/health")
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/ready", responses={503: {"model": ReadinessResponse}})
    async def ready(response: Response) -> ReadinessResponse:
        version = active_version()
        if version is None:
            response.status_code = 503
        return ReadinessResponse(
            ready=version is not None, mode=settings.mode, model_version=version
        )

    @app.get("/model/info", response_model=ModelInfo, responses={503: {"model": ErrorResponse}})
    async def model_info() -> ModelInfo | Response:
        pipeline = app.state.pipeline
        if pipeline is None:
            return error_response(503, "not_ready", None)
        return pipeline.info

    @app.get("/metrics", response_class=Response)
    async def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            code: {"model": ErrorResponse, "description": detail} for code, detail in ERRORS.items()
        },
    )
    async def predict(window: PredictionRequest) -> PredictionResponse | Response:
        pipeline = app.state.pipeline
        if pipeline is None:
            return error_response(503, "not_ready", None)
        version = pipeline.info.model_version
        job = app.state.job
        if job is not None and not job.done():
            return error_response(503, "overloaded", version)

        def finish(future: asyncio.Future) -> None:
            if app.state.job is future:
                busy_metric.set(0)
            if not future.cancelled():
                future.exception()

        loop = asyncio.get_running_loop()
        busy_metric.set(1)
        job = loop.run_in_executor(app.state.worker, pipeline.predict, window)
        app.state.job = job
        job.add_done_callback(finish)

        # A timeout releases the HTTP request and keeps the slot reserved until native work ends.
        completed, _ = await asyncio.wait({job}, timeout=INFERENCE_TIMEOUT_SECONDS)
        if not completed:
            return error_response(504, "inference_timeout", version)
        try:
            result = job.result()
        except Exception:
            LOGGER.exception("Inference failed")
            return error_response(500, "model_error", version)
        decisions.labels(status=result.status, reason=result.reason or "none").inc()
        return result

    return app

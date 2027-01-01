"""FastAPI application entry point and HTTP adapter layer.

Strictly thin routes and middleware only — zero domain/agent business logic lives here.
"""

import shutil
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import Settings, get_settings
from guardrails import GuardrailError
from schemas import ErrorEnvelope, HealthResponse
from storage.base import ConflictError, NotFoundError, SessionRepository
from storage.factory import create_session_store
from telemetry.logger import get_logger
from telemetry.tracing import TracingClient


def resolve_pdf_engine(settings: Settings) -> str:
    """Detect available PDF conversion backend without throwing during health checks."""
    if settings.pdf_render_engine == "reportlab":
        return "reportlab"
    if shutil.which("soffice"):
        return "libreoffice"
    return "reportlab_fallback"


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Application factory enabling isolated test configuration and clean startup."""
    settings = settings_override or get_settings()
    logger = get_logger("cv_builder.api", level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = create_session_store(settings)
        tracer = TracingClient(settings)
        app.state.settings = settings
        app.state.store = store
        app.state.tracer = tracer
        app.state.pdf_engine = resolve_pdf_engine(settings)
        logger.info(
            "Application initialized",
            extra={
                "extra_fields": {
                    "app_env": settings.app_env,
                    "storage": "postgres" if settings.is_postgres else "sqlite",
                    "pdf_engine": app.state.pdf_engine,
                }
            },
        )
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production multi-agent CV Builder & Optimizer enforcing zero-fabrication "
            "verification, provenance-locked facts, and ATS-friendly PDF/DOCX export."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        latency_ms = int((time.perf_counter() - started) * 1000)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "HTTP request completed",
            extra={
                "extra_fields": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                }
            },
        )
        return response

    def _error_response(
        request: Request,
        status_code: int,
        code: str,
        message: str,
        *,
        field: str | None = None,
        retryable: bool = False,
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")
        envelope = ErrorEnvelope(
            code=code,
            message=message,
            field=field,
            request_id=req_id,
            retryable=retryable,
        )
        return JSONResponse(status_code=status_code, content=envelope.model_dump())

    @app.exception_handler(GuardrailError)
    async def handle_guardrail(request: Request, exc: GuardrailError) -> JSONResponse:
        return _error_response(
            request,
            exc.status_code,
            exc.error_code,
            str(exc),
            field=exc.field,
            retryable=exc.retryable,
        )

    @app.exception_handler(NotFoundError)
    async def handle_not_found(request: Request, exc: NotFoundError) -> JSONResponse:
        return _error_response(request, status.HTTP_404_NOT_FOUND, "NOT_FOUND", str(exc))

    @app.exception_handler(ConflictError)
    async def handle_conflict(request: Request, exc: ConflictError) -> JSONResponse:
        return _error_response(request, status.HTTP_409_CONFLICT, "CONFLICT", str(exc))

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first_err.get("loc", [])) or None
        msg = str(first_err.get("msg", "Invalid request payload."))
        return _error_response(
            request,
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "VALIDATION_ERROR",
            msg,
            field=loc,
        )

    @app.get(
        "/health/live",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Liveness probe (zero database or LLM calls)",
    )
    async def health_live(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            environment=settings.app_env,
            storage_backend="postgres" if settings.is_postgres else "sqlite",
            pdf_engine=getattr(request.app.state, "pdf_engine", resolve_pdf_engine(settings)),
            llm_configured=settings.active_api_key_configured(),
            version=settings.app_version,
        )

    @app.get(
        "/health/ready",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Readiness probe verifying database connectivity without billable LLM calls",
    )
    async def health_ready(request: Request) -> JSONResponse | HealthResponse:
        store: SessionRepository = request.app.state.store
        db_ok = store.health_check()
        payload = HealthResponse(
            status="ok" if db_ok else "degraded",
            environment=settings.app_env,
            storage_backend="postgres" if settings.is_postgres else "sqlite",
            pdf_engine=getattr(request.app.state, "pdf_engine", resolve_pdf_engine(settings)),
            llm_configured=settings.active_api_key_configured(),
            version=settings.app_version,
        )
        if not db_ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )
        return payload

    return app


app = create_app()

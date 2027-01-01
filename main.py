"""FastAPI application entry point and HTTP adapter layer.

Strictly thin routes, cookie/CORS/rate-limit enforcement, and OpenAPI docs only.
All domain & agent orchestration lives inside `services/session_service.py`.
"""

import shutil
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, Request, Response, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agents.base import LLMGateway
from config import Settings, get_settings
from guardrails import GuardrailError
from schemas import (
    AnswerSubmission,
    ErrorEnvelope,
    FileArtifactMeta,
    HealthResponse,
    PathMode,
    ProfileEditPatch,
    SessionSummaryResponse,
)
from services.rate_limit import SlidingWindowRateLimiter
from services.session_service import (
    SessionService,
    generate_owner_token,
    hash_owner_token,
)
from storage.base import ConflictError, NotFoundError, SessionRepository
from storage.factory import create_session_store
from telemetry.logger import get_logger
from telemetry.tracing import TracingClient

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"


def resolve_pdf_engine(settings: Settings) -> str:
    """Detect available PDF conversion backend without throwing during health checks."""
    if settings.pdf_render_engine == "reportlab":
        return "reportlab"
    if shutil.which("soffice"):
        return "libreoffice"
    return "reportlab_fallback"


def create_app(
    settings_override: Settings | None = None,
    *,
    llm_client_override: Any | None = None,
) -> FastAPI:
    """Application factory supporting isolated test configuration and fake LLM injection."""
    settings = settings_override or get_settings()
    logger = get_logger("cv_builder.api", level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = create_session_store(settings)
        store.purge_expired_sessions()
        tracer = TracingClient(settings)
        gateway = LLMGateway(settings, client_override=llm_client_override)
        service = SessionService(
            settings=settings,
            store=store,
            gateway=gateway,
            tracer=tracer,
        )
        app.state.settings = settings
        app.state.store = store
        app.state.tracer = tracer
        app.state.service = service
        app.state.limiter = SlidingWindowRateLimiter(settings)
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

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        started = time.perf_counter()

        # Apply per-IP rate limiting on API routes
        if request.url.path.startswith("/api/"):
            limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "limiter", None)
            if limiter is not None:
                client_ip = request.client.host if request.client else "unknown"
                try:
                    limiter.check_ip_request(client_ip)
                except GuardrailError as exc:
                    envelope = ErrorEnvelope(
                        code=exc.error_code,
                        message=str(exc),
                        field=exc.field,
                        request_id=request_id,
                        retryable=exc.retryable,
                    )
                    return JSONResponse(status_code=exc.status_code, content=envelope.model_dump())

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

    def _require_owner_hash(request: Request) -> str:
        raw_cookie = request.cookies.get(settings.owner_cookie_name)
        if not raw_cookie:
            raise NotFoundError("Session not found.")
        return hash_owner_token(raw_cookie, settings)

    # -----------------------------------------------------------------------
    # UI & Health Routes
    # -----------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def serve_frontend() -> Response:
        index_path = FRONTEND_DIR / "index.html"
        if index_path.exists():
            return HTMLResponse(index_path.read_text(encoding="utf-8"))
        return JSONResponse({"message": "CV Builder API is running. Visit /docs for OpenAPI."})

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

    # -----------------------------------------------------------------------
    # Multi-Turn Session API Routes (/api/v1/sessions)
    # -----------------------------------------------------------------------

    @app.post(
        "/api/v1/sessions",
        response_model=SessionSummaryResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Sessions"],
        summary="Start a Path A (scratch) or Path B (optimize CV) session",
        responses={
            201: {"description": "Session created and initial analysis/question returned."},
            400: {
                "model": ErrorEnvelope,
                "description": "Invalid/non-JD text, scanned PDF, or injection.",
            },
            413: {"model": ErrorEnvelope, "description": "File > 5 MiB or JD > 20,000 chars."},
            415: {
                "model": ErrorEnvelope,
                "description": "Unsupported file type (must be PDF or DOCX).",
            },
            422: {
                "model": ErrorEnvelope,
                "description": "Mode/file mismatch or invalid form fields.",
            },
            429: {"model": ErrorEnvelope, "description": "Session or IP rate limit exceeded."},
        },
    )
    async def create_session(
        request: Request,
        response: Response,
        jd_text: str = Form(..., description="Target job description text."),
        mode: PathMode | None = Form(
            default=None,
            description="Optional explicit mode assertion ('A' or 'B').",
        ),
        cv_file: UploadFile | None = File(
            default=None,
            description="Existing CV file (PDF or DOCX) for Path B.",
        ),
    ) -> SessionSummaryResponse:
        service: SessionService = request.app.state.service
        limiter: SlidingWindowRateLimiter = request.app.state.limiter

        raw_owner = request.cookies.get(settings.owner_cookie_name)
        is_new_cookie = not raw_owner
        if not raw_owner:
            raw_owner = generate_owner_token()
        owner_hash = hash_owner_token(raw_owner, settings)

        client_ip = request.client.host if request.client else "unknown"
        limiter.check_session_creation(f"{owner_hash}:{client_ip}")

        cv_bytes: bytes | None = None
        cv_filename: str | None = None
        cv_content_type: str | None = None
        if cv_file is not None and cv_file.filename:
            cv_filename = cv_file.filename
            cv_content_type = cv_file.content_type
            cv_bytes = await cv_file.read()

        summary = service.create_session(
            owner_token_hash=owner_hash,
            jd_text=jd_text,
            mode=mode,
            cv_filename=cv_filename,
            cv_content_type=cv_content_type,
            cv_bytes=cv_bytes,
        )
        if is_new_cookie:
            response.set_cookie(
                key=settings.owner_cookie_name,
                value=raw_owner,
                httponly=True,
                samesite="lax",
                secure=settings.cookie_secure,
                max_age=settings.session_ttl_hours * 3600,
            )
        return summary

    @app.get(
        "/api/v1/sessions/{session_id}",
        response_model=SessionSummaryResponse,
        tags=["Sessions"],
        summary="Read current session state, question, profile, gaps, activity, and artifacts",
        responses={404: {"model": ErrorEnvelope}},
    )
    async def get_session(session_id: str, request: Request) -> SessionSummaryResponse:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.get_session(session_id, owner_hash)

    @app.post(
        "/api/v1/sessions/{session_id}/answers",
        response_model=SessionSummaryResponse,
        tags=["Sessions"],
        summary="Submit one interview answer, skip, denial, or finish action",
        responses={
            400: {"model": ErrorEnvelope},
            404: {"model": ErrorEnvelope},
            409: {"model": ErrorEnvelope},
        },
    )
    async def submit_answer(
        session_id: str,
        payload: AnswerSubmission,
        request: Request,
    ) -> SessionSummaryResponse:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.submit_answer(
            session_id=session_id,
            owner_token_hash=owner_hash,
            submission=payload,
        )

    @app.patch(
        "/api/v1/sessions/{session_id}/profile",
        response_model=SessionSummaryResponse,
        tags=["Sessions"],
        summary="Apply profile edits (invalidates prior confirmation and drafts)",
        responses={
            400: {"model": ErrorEnvelope},
            404: {"model": ErrorEnvelope},
            409: {"model": ErrorEnvelope},
        },
    )
    async def patch_profile(
        session_id: str,
        patch: ProfileEditPatch,
        request: Request,
    ) -> SessionSummaryResponse:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.patch_profile(
            session_id=session_id,
            owner_token_hash=owner_hash,
            patch=patch,
        )

    @app.post(
        "/api/v1/sessions/{session_id}/confirm",
        response_model=SessionSummaryResponse,
        tags=["Sessions"],
        summary="Explicitly confirm the reviewed profile revision before generation",
        responses={404: {"model": ErrorEnvelope}, 409: {"model": ErrorEnvelope}},
    )
    async def confirm_profile(session_id: str, request: Request) -> SessionSummaryResponse:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.confirm_profile(session_id=session_id, owner_token_hash=owner_hash)

    @app.post(
        "/api/v1/sessions/{session_id}/generate",
        response_model=SessionSummaryResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Sessions"],
        summary="Run Writer <-> Fact-Checker verification, ATS scoring, and PDF/DOCX export",
        responses={
            200: {"description": "Idempotent replay returning already-generated bundle."},
            201: {"description": "Verified CV bundle generated."},
            404: {"model": ErrorEnvelope},
            409: {
                "model": ErrorEnvelope,
                "description": "Profile unconfirmed or interview incomplete.",
            },
            503: {"model": ErrorEnvelope, "description": "Upstream LLM unavailable after retries."},
        },
    )
    async def generate_cv(
        session_id: str,
        request: Request,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> SessionSummaryResponse:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        key = idempotency_key or f"auto-{uuid.uuid4().hex[:10]}"
        summary, is_replay = service.generate_cv(
            session_id=session_id,
            owner_token_hash=owner_hash,
            idempotency_key=key,
        )
        if is_replay:
            response.status_code = status.HTTP_200_OK
        return summary

    @app.get(
        "/api/v1/sessions/{session_id}/ats",
        tags=["Sessions"],
        summary="Read baseline (Path B) and final ATS score reports",
        responses={404: {"model": ErrorEnvelope}, 409: {"model": ErrorEnvelope}},
    )
    async def get_ats(session_id: str, request: Request) -> dict[str, Any]:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.get_ats_report(session_id, owner_hash)

    @app.get(
        "/api/v1/sessions/{session_id}/activity",
        tags=["Sessions"],
        summary="Read ordered Agent Activity and Fact-Checker verdicts",
        responses={404: {"model": ErrorEnvelope}},
    )
    async def get_activity(session_id: str, request: Request) -> dict[str, Any]:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.get_activity(session_id, owner_hash)

    @app.get(
        "/api/v1/sessions/{session_id}/files",
        response_model=list[FileArtifactMeta],
        tags=["Files"],
        summary="List verified PDF and DOCX artifacts for a completed session",
        responses={404: {"model": ErrorEnvelope}, 409: {"model": ErrorEnvelope}},
    )
    async def list_files(session_id: str, request: Request) -> list[FileArtifactMeta]:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        return service.list_files(session_id, owner_hash)

    @app.get(
        "/api/v1/sessions/{session_id}/files/{fmt}",
        tags=["Files"],
        summary="Download generated CV as PDF or editable DOCX",
        responses={404: {"model": ErrorEnvelope}, 409: {"model": ErrorEnvelope}},
    )
    async def download_file(session_id: str, fmt: str, request: Request) -> FileResponse:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        file_path, media_type = service.get_file_path(session_id, owner_hash, fmt.lower())
        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            filename=file_path.name,
            headers={"Cache-Control": "private, no-store"},
        )

    @app.delete(
        "/api/v1/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Sessions"],
        summary="Delete session state, idempotency records, and artifact files",
        responses={404: {"model": ErrorEnvelope}},
    )
    async def delete_session(session_id: str, request: Request) -> Response:
        owner_hash = _require_owner_hash(request)
        service: SessionService = request.app.state.service
        service.delete_session(session_id, owner_hash)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()

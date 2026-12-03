"""Inspection REST API.

Run (factory mode, so nothing heavy happens at import time):
    uvicorn api.main:create_app --factory --host 127.0.0.1 --port 8000 --no-server-header

Security controls in this module:
    * per-machine API keys from the database (hashed, scoped, expiring, revocable), failed-auth
      throttling per IP; 401 for bad keys, 403 for missing scope
    * pre-auth gate: blocked clients and missing/malformed keys are rejected before any body is read
    * per-key rate limits (separate, stricter limit for inference)
    * request body limit enforced before multipart parsing; image re-validated by content
    * bounded inference concurrency with queue timeout (503 instead of unbounded queueing)
    * Trusted-Host check, strict CORS (off by default), security headers, no server banner
    * OpenAPI docs disabled in production; errors never expose stack traces or input echoes
"""

import asyncio
import logging
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.pipeline.inspection_pipeline import InspectionPipeline, PipelineError
from src.preprocessing.image_processor import ImageValidationError
from src.reporting.schemas import (
    PRODUCT_ID_PATTERN,
    InspectionReport,
    InspectionStatus,
    InspectionSummary,
    ProductStats,
)
from src.security.middleware import BodySizeLimitMiddleware, PreAuthGateMiddleware, SecurityHeadersMiddleware
from src.security.rate_limit import RateLimiter
from src.storage.api_keys import APIKeyStore, KeyPrincipal, is_well_formed
from src.storage.database import InspectionRepository
from src.storage.image_store import ImageStore
from src.utils.config import AppConfig
from src.utils.logging_setup import configure_logging, safe_for_log

logger = logging.getLogger("api")

_MULTIPART_OVERHEAD = 64 * 1024
READ_RATE_LIMIT_PER_MINUTE = 600
# Swagger UI (development only) loads its JS/CSS from jsDelivr and starts with an inline script.
_DOCS_CSP = (b"default-src 'none'; script-src https://cdn.jsdelivr.net 'unsafe-inline'; "
             b"style-src https://cdn.jsdelivr.net; img-src https://fastapi.tiangolo.com data:; "
             b"connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")


def build_app(
    config: AppConfig,
    key_store: APIKeyStore,
    repository: InspectionRepository,
    image_store: ImageStore,
    pipeline_factory: Callable[[], InspectionPipeline],
) -> FastAPI:
    api_cfg = config.api
    max_upload = config.image_limits.max_upload_bytes

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fail closed: if a model cannot be loaded or verified, the server does not start.
        app.state.pipeline = await run_in_threadpool(pipeline_factory)
        logger.info("pipeline ready")
        if await run_in_threadpool(key_store.active_count) == 0:
            logger.warning("no active API keys: every request will be rejected. "
                           "Create one with: python -m src.security.keys create --name <machine> --scope inspect")
        try:
            yield
        finally:
            repository.dispose()
            key_store.dispose()

    docs_enabled = not config.is_production
    app = FastAPI(
        title="Industrial Vision AI",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
    auth_failures = RateLimiter(api_cfg.auth_failures_per_minute)
    inference_limiter = RateLimiter(api_cfg.rate_limit_per_minute)
    read_limiter = RateLimiter(READ_RATE_LIMIT_PER_MINUTE)
    inference_slots = asyncio.Semaphore(api_cfg.max_concurrent_inferences)

    # Middleware: the last added is the outermost.
    if api_cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=api_cfg.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type"],
        )
    app.add_middleware(PreAuthGateMiddleware, failures=auth_failures, is_well_formed=is_well_formed)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=max_upload + _MULTIPART_OVERHEAD)  # bounds the gate's drain
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=api_cfg.allowed_hosts)
    app.add_middleware(SecurityHeadersMiddleware, enable_hsts=api_cfg.enable_hsts,
                       csp_overrides={"/docs": _DOCS_CSP} if docs_enabled else None)

    def _authenticate(request: Request, presented: str | None, scope: str) -> KeyPrincipal:
        # Note: behind a reverse proxy this is the proxy's address unless uvicorn is started with
        # --proxy-headers --forwarded-allow-ips=<proxy ip>. Never trust X-Forwarded-For blindly.
        client_ip = request.client.host if request.client else "unknown"
        if auth_failures.blocked(client_ip):
            raise HTTPException(429, "Too many failed authentication attempts", headers={"Retry-After": "60"})
        principal = key_store.verify(presented)  # sync DB call: FastAPI runs sync deps in a threadpool
        if principal is None:
            auth_failures.hit(client_ip)
            logger.warning("rejected request with invalid API key from %s", safe_for_log(client_ip))
            raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})
        if scope not in principal.scopes:
            logger.warning("key %s (%s) lacks scope %r", principal.key_id, principal.name, scope)
            raise HTTPException(403, "API key is not allowed to perform this action")
        return principal

    def read_access(request: Request, key: str | None = Security(api_key_header)) -> KeyPrincipal:
        principal = _authenticate(request, key, "read")
        if not read_limiter.hit(principal.key_id):
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})
        return principal

    def inference_access(request: Request, key: str | None = Security(api_key_header)) -> KeyPrincipal:
        principal = _authenticate(request, key, "inspect")
        if not inference_limiter.hit(principal.key_id):
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})
        return principal

    # ---------- error handling: no stack traces, no echo of user input ----------

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "invalid")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors[:20]})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("unhandled error (request_id=%s)", request_id)
        return JSONResponse(status_code=500, content={"detail": "Internal server error", "request_id": request_id})

    # ---------- routes ----------

    @app.get("/health", include_in_schema=False)
    async def health(request: Request) -> dict:
        ready = getattr(request.app.state, "pipeline", None) is not None
        return {"status": "ok" if ready else "starting"}

    @app.post("/api/v1/inspections", response_model=InspectionReport, status_code=201)
    async def create_inspection(
        request: Request,
        file: Annotated[UploadFile, File(description="JPEG or PNG image")],
        product_id: Annotated[str, Form(pattern=PRODUCT_ID_PATTERN)],
        principal: Annotated[KeyPrincipal, Depends(inference_access)],
    ) -> InspectionReport:
        try:
            data = await file.read(max_upload + 1)
        finally:
            await file.close()
        if len(data) > max_upload:
            raise HTTPException(413, "File is too large")

        try:
            await asyncio.wait_for(inference_slots.acquire(), timeout=api_cfg.queue_timeout_seconds)
        except TimeoutError:
            raise HTTPException(503, "Server is busy, retry later", headers={"Retry-After": "10"}) from None
        try:
            pipeline: InspectionPipeline = request.app.state.pipeline
            outcome = await run_in_threadpool(pipeline.inspect, data, product_id)
        except ImageValidationError as exc:
            raise HTTPException(422, str(exc)) from None  # messages are written to be client-safe
        except PipelineError:
            raise HTTPException(500, "Inspection failed") from None
        finally:
            inference_slots.release()

        report = outcome.report
        inspection_uuid = uuid.UUID(report.inspection_id)
        stored = False
        if api_cfg.store_images:
            await run_in_threadpool(image_store.save, inspection_uuid, "original", outcome.original_png)
            await run_in_threadpool(image_store.save, inspection_uuid, "overlay", outcome.overlay_png)
            stored = True
        await run_in_threadpool(repository.save, report, principal.key_id, stored)
        logger.info("inspection %s product=%s status=%s score=%.4f key=%s (%s)", report.inspection_id,
                    report.product_id, report.inspection_status.value, report.anomaly_score,
                    principal.key_id, principal.name)
        return report

    @app.get("/api/v1/inspections", response_model=list[InspectionSummary])
    async def list_inspections(
        _: Annotated[KeyPrincipal, Depends(read_access)],
        limit: int = Query(20, ge=1, le=api_cfg.max_list_limit),
        offset: int = Query(0, ge=0, le=1_000_000),
        product_id: str | None = Query(None, pattern=PRODUCT_ID_PATTERN),
        status: InspectionStatus | None = None,
    ) -> list[InspectionSummary]:
        return await run_in_threadpool(repository.list, limit, offset, product_id, status)

    @app.get("/api/v1/inspections/{inspection_id}", response_model=InspectionReport)
    async def get_inspection(
        inspection_id: uuid.UUID,
        _: Annotated[KeyPrincipal, Depends(read_access)],
    ) -> InspectionReport:
        found = await run_in_threadpool(repository.get, inspection_id)
        if found is None:
            raise HTTPException(404, "Inspection not found")
        return found[0]

    @app.get("/api/v1/inspections/{inspection_id}/images/{kind}", response_class=FileResponse)
    async def get_inspection_image(
        inspection_id: uuid.UUID,
        kind: Literal["original", "overlay"],
        _: Annotated[KeyPrincipal, Depends(read_access)],
    ) -> FileResponse:
        found = await run_in_threadpool(repository.get, inspection_id)
        if found is None or not found[1]:
            raise HTTPException(404, "Image not found")
        path = image_store.get(inspection_id, kind)
        if path is None:
            raise HTTPException(404, "Image not found")
        return FileResponse(path, media_type="image/png",
                            headers={"Content-Disposition": f'inline; filename="{kind}.png"'})

    @app.get("/api/v1/stats", response_model=list[ProductStats])
    async def stats(
        _: Annotated[KeyPrincipal, Depends(read_access)],
        limit: int = Query(50, ge=1, le=api_cfg.max_list_limit),
    ) -> list[ProductStats]:
        return await run_in_threadpool(repository.stats, limit)

    return app


def create_app() -> FastAPI:
    """Uvicorn factory: reads config + secrets from the environment and loads real models."""
    from src.pipeline.inspection_pipeline import build_pipeline
    from src.utils.config import Secrets, load_config, resolve_database_url

    configure_logging()
    secrets = Secrets()
    config = load_config(secrets.config_path, secrets.environment)
    db_url = resolve_database_url(config, secrets)
    key_store = APIKeyStore(db_url)
    repository = InspectionRepository(db_url)
    image_store = ImageStore(config.storage_dir)
    logger.info("starting in %s mode", config.environment)
    return build_app(config, key_store, repository, image_store, lambda: build_pipeline(config))

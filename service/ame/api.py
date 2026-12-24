import hmac
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse

from ame.config import Settings
from ame.deletion import delete_source
from ame.domain import CorrectionRequest, MessageRequest, ProviderError, RecallRequest, ServiceError
from ame.ingestion import submit_message
from ame.providers import Provider
from ame.retrieval import get_memory, retrieve
from ame.storage import Database


def create_app(settings=None, provider=None):
    settings = settings or Settings()
    db = Database(settings)
    provider = provider or Provider(settings)

    @asynccontextmanager
    async def lifespan(app):
        db.check()
        for identity in settings.api_keys.values():
            db.ensure_scope(identity)
        yield
        db.engine.dispose()

    app = FastAPI(title="AME Memory Service", version="0.1.0", lifespan=lifespan)
    app.state.db, app.state.provider = db, provider

    def identity(x_api_key: str = Header(default="")):
        for key, scope in settings.api_keys.items():
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                return scope
        raise ServiceError("unauthorized", 401)

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status, content={"error": exc.code})

    @app.exception_handler(ProviderError)
    async def provider_error(request: Request, exc: ProviderError):
        return JSONResponse(status_code=503, content={"error": exc.code})

    @app.get("/health")
    def health():
        return {"status": "alive"}

    @app.get("/ready")
    def ready():
        try:
            db.check()
        except Exception:
            return JSONResponse(
                status_code=503, content={"status": "not_ready", "error": "database_or_schema_unavailable"}
            )
        configured = settings.provider == "offline" or (
            settings.provider == "cloud"
            and all(
                [
                    settings.llm_base_url,
                    settings.llm_api_key,
                    settings.llm_model,
                    settings.embed_base_url,
                    settings.embed_api_key,
                    settings.embed_model,
                ]
            )
        )
        return JSONResponse(
            status_code=200 if configured else 503,
            content={
                "status": "ready" if configured else "not_ready",
                "provider_mode": settings.provider,
                "embedding_dimensions": settings.embedding_dimensions,
                "model_configured": bool(configured),
            },
        )

    @app.post("/v1/messages", status_code=202)
    def messages(body: MessageRequest, scope=Depends(identity)):
        return submit_message(db, scope, body)

    @app.get("/v1/jobs/{job_id}")
    def job(job_id: UUID, scope=Depends(identity)):
        with db.transaction(scope) as r:
            row = r.one(
                "SELECT id,source_id,kind,status,stage,attempts,error_code,result,available_at FROM job WHERE id=:id",
                id=job_id,
            )
            if not row:
                raise ServiceError("not_found", 404)
            return row

    @app.post("/v1/jobs/{job_id}/retry", status_code=202)
    def retry(job_id: UUID, scope=Depends(identity)):
        with db.transaction(scope) as r:
            r.lock_scope()
            row = r.one(
                "SELECT j.*,s.deleted_at FROM job j JOIN source_message s ON s.id=j.source_id WHERE j.id=:id FOR UPDATE OF j",
                id=job_id,
            )
            if not row:
                raise ServiceError("not_found", 404)
            if row["status"] != "FAILED" or (row["kind"] == "INGEST" and row["deleted_at"]):
                raise ServiceError("job_not_retryable", 409)
            r.execute(
                "UPDATE job SET status='PENDING',attempts=0,available_at=now(),error_code=NULL WHERE id=:id",
                id=job_id,
            )
            return {"job_id": job_id, "status": "PENDING"}

    @app.post("/v1/recall")
    def recall(body: RecallRequest, scope=Depends(identity)):
        return retrieve(db, scope, provider, body)

    @app.get("/v1/memories/{node_id}")
    def memory(node_id: UUID, scope=Depends(identity)):
        return get_memory(db, scope, node_id)

    @app.post("/v1/memory/corrections", status_code=202)
    def correction(body: CorrectionRequest, scope=Depends(identity)):
        with db.transaction(scope) as r:
            target = r.one(
                "SELECT s.conversation_id,s.project_id FROM memory_node n JOIN source_message s ON s.id=n.source_id WHERE n.id=:id AND n.status<>'TOMBSTONED' AND s.deleted_at IS NULL",
                id=body.target_id,
            )
        if not target:
            raise ServiceError("not_found", 404)
        # Timestamp tied to request makes repeated submissions hash-identical.
        message = MessageRequest(
            external_message_id="correction:" + body.idempotency_key,
            conversation_id=target["conversation_id"],
            project_id=target["project_id"],
            role="user",
            text=body.text,
            sent_at=body.effective_at,
        )
        return submit_message(
            db, scope, message, body.model_dump(mode="json", exclude={"text", "idempotency_key"})
        )

    @app.delete("/v1/memory/sources/{source_id}")
    def delete(source_id: UUID, scope=Depends(identity)):
        return delete_source(db, scope, source_id)

    return app


app = create_app()

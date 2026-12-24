import hashlib
import logging
import threading
import time
from uuid import uuid4

from ame.config import Settings
from ame.deletion import purge
from ame.domain import ExtractionResult, ProviderError, ServiceError
from ame.ingestion import activate, canonical_inputs, load_input, prepare_facts
from ame.predicates import REGISTRY
from ame.predicates import VERSION as CONTRACT_VERSION
from ame.providers import Provider
from ame.storage import Database, dumps

log = logging.getLogger("ame.worker")


class Worker:
    def __init__(self, db, provider):
        self.db, self.provider = db, provider

    def claim(self, identity):
        with self.db.transaction(identity) as r:
            row = r.one("""SELECT * FROM job WHERE ((status IN ('PENDING','RETRY_WAIT') AND available_at<=now())
                OR (status='RUNNING' AND lease_until<now())) ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1""")
            if not row:
                return None
            if row["attempts"] >= 3:
                r.execute(
                    "UPDATE job SET status='FAILED',error_code='attempts_exhausted',lease_token=NULL WHERE id=:id",
                    id=row["id"],
                )
                return None
            token = uuid4()
            r.execute(
                "UPDATE job SET status='RUNNING',attempts=attempts+1,lease_token=:token,lease_until=now()+interval '120 seconds' WHERE id=:id",
                token=token,
                id=row["id"],
            )
            row.update(lease_token=token, attempts=row["attempts"] + 1)
            return row

    def checkpoint(self, identity, job, stage, artifacts):
        with self.db.transaction(identity) as r:
            changed = r.execute(
                "UPDATE job SET stage=:stage,artifacts=CAST(:a AS jsonb) WHERE id=:id AND lease_token=:token AND status='RUNNING'",
                stage=stage,
                a=dumps(artifacts),
                id=job["id"],
                token=job["lease_token"],
            ).rowcount
            if changed != 1:
                raise ServiceError("lease_lost", 409)

    def _heartbeat(self, identity, job, stop):
        while not stop.wait(30):
            try:
                with self.db.transaction(identity) as r:
                    changed = r.execute(
                        "UPDATE job SET lease_until=now()+interval '120 seconds' WHERE id=:id AND lease_token=:token AND status='RUNNING'",
                        id=job["id"],
                        token=job["lease_token"],
                    ).rowcount
                    if not changed:
                        return
            except Exception:
                log.warning("heartbeat_failed job=%s", job["id"])
                return

    def run_once(self, identity):
        job = self.claim(identity)
        if not job:
            return False
        stop = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(identity, job, stop), daemon=True)
        heartbeat.start()
        try:
            if job["kind"] == "PURGE":
                with self.db.transaction(identity) as r:
                    r.lock_scope()
                    owned = r.one(
                        "SELECT id FROM job WHERE id=:id AND lease_token=:t AND status='RUNNING' FOR UPDATE",
                        id=job["id"],
                        t=job["lease_token"],
                    )
                    if not owned:
                        raise ServiceError("lease_lost", 409)
                    purge(r, job["source_id"], job["artifacts"].get("nodes", []))
                    r.execute(
                        "UPDATE job SET status='SUCCEEDED',stage='PURGED',artifacts='{}',lease_token=NULL WHERE id=:id",
                        id=job["id"],
                    )
                return True
            with self.db.transaction(identity) as r:
                source, context = load_input(r, job["source_id"])
            artifacts = job["artifacts"]
            if "extraction" not in artifacts:
                if source["role"] == "assistant" or not source["text"].strip():
                    extraction = ExtractionResult(decision="SKIP", reason_code="CONTEXT_ONLY_OR_EMPTY")
                else:
                    extraction = self.provider.extract(source, context)
                artifacts["extraction"] = extraction.model_dump(mode="json")
                self.checkpoint(identity, job, "EXTRACTED", artifacts)
            extraction = ExtractionResult.model_validate(artifacts["extraction"])
            candidates, rejected = prepare_facts(source, context, extraction)
            if source.get("correction") and not candidates:
                raise ServiceError("correction_has_no_valid_fact", 422)
            with self.db.transaction(identity) as r:
                prepared_inputs = canonical_inputs(
                    r, source, candidates, {str(s["id"]): s for s in [source, *context]}
                )
            texts, _ = prepared_inputs
            vector_input = hashlib.sha256(dumps(texts).encode()).hexdigest()
            if candidates and artifacts.get("model_id") not in (None, self.db.settings.embedding_id):
                raise ServiceError("checkpoint_model_mismatch", 409)
            if candidates and ("vectors" not in artifacts or artifacts.get("vector_input") != vector_input):
                artifacts["vectors"] = self.provider.embed(texts)
                artifacts["model_id"] = self.db.settings.embedding_id
                artifacts["vector_input"] = vector_input
                self.checkpoint(identity, job, "EMBEDDED", artifacts)
            if candidates and artifacts.get("model_id") != self.db.settings.embedding_id:
                raise ServiceError("checkpoint_model_mismatch", 409)
            with self.db.transaction(identity) as r:
                r.lock_scope()
                owned = r.one(
                    "SELECT id FROM job WHERE id=:id AND lease_token=:t AND status='RUNNING' AND lease_until>now() FOR UPDATE",
                    id=job["id"],
                    t=job["lease_token"],
                )
                if not owned:
                    raise ServiceError("lease_lost", 409)
                fresh = r.one(
                    "SELECT id FROM source_message WHERE id=:id AND deleted_at IS NULL", id=source["id"]
                )
                if not fresh:
                    raise ServiceError("source_deleted", 410)
                ids = (
                    activate(
                        r,
                        source,
                        candidates,
                        artifacts.get("vectors", []),
                        self.db.settings.embedding_id,
                        prepared_inputs=prepared_inputs,
                    )
                    if candidates
                    else []
                )
                if not candidates:
                    r.execute("UPDATE source_message SET status='SKIPPED' WHERE id=:id", id=source["id"])
                result = {
                    "fact_ids": ids,
                    "decision": "KEEP" if ids else ("REJECTED" if rejected else "SKIP"),
                    "reason_code": "ALL_CANDIDATES_REJECTED"
                    if rejected and not ids
                    else extraction.reason_code,
                    "predicate_contract_version": CONTRACT_VERSION,
                    "contract_checks": [
                        {
                            "candidate_index": i,
                            "status": "CHECKED" if f.predicate in REGISTRY else "UNREGISTERED",
                        }
                        for i, f in enumerate(candidates)
                    ],
                    "rejected": rejected,
                    "provider_mode": self.db.settings.provider,
                    "extractor_version": (
                        "offline-fixture"
                        if self.db.settings.provider == "offline"
                        else self.provider.settings.extraction_prompt
                    ),
                }
                r.execute(
                    "UPDATE job SET status='SUCCEEDED',stage='COMPLETE',result=CAST(:r AS jsonb),artifacts='{}',lease_token=NULL,lease_until=NULL,error_code=NULL WHERE id=:id",
                    r=dumps(result),
                    id=job["id"],
                )
        except (ProviderError, ServiceError) as e:
            retry = isinstance(e, ProviderError) and e.transient and job["attempts"] < 3
            wait = (
                (e.retry_after if e.retry_after is not None else 2 ** job["attempts"])
                if isinstance(e, ProviderError)
                else 0
            )
            with self.db.transaction(identity) as r:
                r.execute(
                    "UPDATE job SET status=:s,error_code=:e,result=CAST(:result AS jsonb),available_at=now()+make_interval(secs => :delay),lease_token=NULL,lease_until=NULL WHERE id=:id AND lease_token=:t",
                    s="RETRY_WAIT" if retry else ("CANCELLED" if e.code == "source_deleted" else "FAILED"),
                    e=e.code,
                    delay=wait,
                    id=job["id"],
                    t=job["lease_token"],
                    result=dumps({"diagnostics": getattr(e, "diagnostics", [])}),
                )
        except Exception as e:
            log.error("job_failed id=%s type=%s", job["id"], type(e).__name__)
            with self.db.transaction(identity) as r:
                r.execute(
                    "UPDATE job SET status='FAILED',error_code=:e,lease_token=NULL WHERE id=:id AND lease_token=:t",
                    e="internal_" + type(e).__name__,
                    id=job["id"],
                    t=job["lease_token"],
                )
            raise
        finally:
            stop.set()
            heartbeat.join(timeout=2)
        return True

    def expire_skipped(self, identity):
        with self.db.transaction(identity) as r:
            r.lock_scope()
            # A skipped message can still support later coreference: retain while referenced by a live fact.
            r.execute("""UPDATE source_message s SET text=NULL WHERE status='SKIPPED' AND received_at<now()-interval '30 days'
                AND NOT EXISTS(SELECT 1 FROM evidence e JOIN memory_node n ON n.id=e.fact_id WHERE e.source_id=s.id AND n.status<>'TOMBSTONED')""")


def main():
    logging.basicConfig(level=logging.INFO)
    settings = Settings()
    db = Database(settings)
    db.check()
    scopes = {(x.tenant_id, x.subject_id): x for x in settings.api_keys.values()}
    for identity in scopes.values():
        db.ensure_scope(identity)
    worker = Worker(db, Provider(settings))
    last_cleanup = 0
    while True:
        worked = False
        for identity in scopes.values():
            try:
                worked = worker.run_once(identity) or worked
                if time.monotonic() - last_cleanup > 3600:
                    worker.expire_skipped(identity)
            except Exception as e:
                log.error("worker_iteration_failed type=%s", type(e).__name__)
        if time.monotonic() - last_cleanup > 3600:
            last_cleanup = time.monotonic()
        if not worked:
            time.sleep(0.5)


if __name__ == "__main__":
    main()

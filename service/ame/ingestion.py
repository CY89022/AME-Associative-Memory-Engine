import hashlib
from uuid import uuid4

from ame.algorithms import canonical, frequencies, parse_time, validate_provenance
from ame.domain import Mention, ProviderError, ServiceError
from ame.entities import PRONOUNS, resolve_entity
from ame.mentions import bind_mentions
from ame.predicates import REGISTRY, validate_contract
from ame.revision import apply_correction, recompute
from ame.storage import dumps


def submit_message(db, identity, request, correction=None):
    if len(request.text) > 12000:
        raise ServiceError("message_too_long", 413)
    digest = hashlib.sha256(
        dumps({**request.model_dump(mode="json"), "correction": correction}).encode()
    ).hexdigest()
    db.ensure_scope(identity)
    with db.transaction(identity) as r:
        r.lock_scope()
        old = r.one(
            "SELECT s.*,j.id AS job_id FROM source_message s JOIN job j ON j.source_id=s.id AND j.kind='INGEST' WHERE s.source_app=:app AND s.external_message_id=:external",
            app=identity.source_app,
            external=request.external_message_id,
        )
        if old:
            if old["payload_hash"] != digest:
                raise ServiceError("idempotency_conflict", 409)
            return {"source_id": old["id"], "job_id": old["job_id"], "status": old["status"]}
        if correction:
            target = r.one("SELECT version,status FROM memory_node WHERE id=:id", id=correction["target_id"])
            if not target or target["status"] == "TOMBSTONED":
                raise ServiceError("not_found", 404)
            if target["version"] != correction["expected_version"]:
                raise ServiceError("version_conflict", 409)
        sid, jid = uuid4(), uuid4()
        r.insert(
            "source_message",
            {
                "id": sid,
                "source_app": identity.source_app,
                **request.model_dump(),
                "payload_hash": digest,
                "correction": correction,
            },
            ("correction",),
        )
        r.insert("job", {"id": jid, "source_id": sid})
        r.audit("MESSAGE_ACCEPTED", sid)
        return {"source_id": sid, "job_id": jid, "status": "RECEIVED"}


def load_input(repo, source_id):
    source = repo.one("SELECT * FROM source_message WHERE id=:id AND deleted_at IS NULL", id=source_id)
    if not source:
        raise ServiceError("source_deleted", 410)
    rows = repo.rows(
        """SELECT * FROM source_message WHERE conversation_id=:c AND source_app=:app AND id<>:id
        AND deleted_at IS NULL AND text IS NOT NULL AND sent_at<=:time AND received_at<:received
        ORDER BY sent_at DESC,received_at DESC,id LIMIT 10""",
        c=source["conversation_id"],
        app=source["source_app"],
        id=source_id,
        time=source["sent_at"],
        received=source["received_at"],
    )
    context, total = [], 0
    for row in rows:
        if total + len(row["text"]) > 12000:
            break
        context.append(row)
        total += len(row["text"])
    return source, list(reversed(context))


def prepare_facts(source, context, extraction):
    if source["role"] == "assistant":
        return [], ["assistant_not_personal_evidence"] if extraction.facts else []
    sources = {str(s["id"]): s for s in [source, *context]}
    accepted, rejected, seen = [], [], set()
    for candidate in extraction.facts:
        try:
            spans = validate_provenance(candidate.source_spans, sources, source["id"])
            fact = candidate.model_copy(update={"source_spans": spans})
            # Server identity anchoring precedes type checks; missing model kind defaults to CONCEPT.
            if source["role"] == "user":
                anchored = {}
                for field in ("subject", "speaker", "object_entity"):
                    mention = getattr(fact, field)
                    if mention and mention.name in {"我", "本人", "用户"}:
                        anchored[field] = mention.model_copy(update={"kind": "PERSON"})
                fact = fact.model_copy(update=anchored)
            support = " ".join(s.quote for s in spans if s.role == "SUPPORT")
            fact, _ = validate_contract(fact, support)
            if fact.modality == "HYPOTHETICAL":
                raise ValueError("hypothetical_not_memory")
            if source["role"] == "tool":
                fact = fact.model_copy(
                    update={
                        "modality": "REPORTED",
                        "speaker": Mention(name=f"工具:{source['source_app']}", kind="ORG"),
                    }
                )
                if fact.subject.name in {"我", "本人", "用户"}:
                    fact = fact.model_copy(update={"subject": fact.speaker})
            key = dumps({k: v for k, v in fact.model_dump(mode="json").items() if k != "source_spans"})
            if key not in seen:
                accepted.append(fact)
                seen.add(key)
        except ValueError as e:
            rejected.append(str(e))
    return accepted, rejected


def canonical_inputs(repo, source, candidates, sources):
    """Read-only entity resolution before embedding; source quotes remain unchanged."""
    texts, bindings = [], []
    for candidate in candidates:
        quotes = [sources[str(s.source_id)]["text"] for s in candidate.source_spans if s.role == "CONTEXT"]
        updates, bound = {}, []
        for field in ("subject", "speaker", "object_entity"):
            mention = getattr(candidate, field)
            if mention is None:
                bound.append(None)
                continue
            entity_id, unresolved = resolve_entity(repo, mention, source, quotes, persist=False)
            bound.append([str(entity_id) if entity_id else None, unresolved])
            if entity_id and mention.name in PRONOUNS:
                name = repo.one("SELECT name FROM entity WHERE id=:id", id=entity_id)["name"]
                updates[field] = mention.model_copy(update={"name": name})
        texts.append(canonical(candidate.model_copy(update=updates)))
        bindings.append(bound)
    return texts, bindings


def activate(repo, source, candidates, vectors, model_id, prepared_inputs=None):
    repo.lock_scope()
    # Lock source/context rows in a deterministic order. Deletion uses the scope lock too.
    source_ids = sorted({span.source_id for f in candidates for span in f.source_spans}, key=str)
    fresh = {}
    for sid in source_ids:
        row = repo.one("SELECT * FROM source_message WHERE id=:id AND deleted_at IS NULL FOR UPDATE", id=sid)
        if not row:
            raise ServiceError("source_deleted", 410)
        fresh[str(sid)] = row
    for fact in candidates:
        validate_provenance(fact.source_spans, fresh, source["id"])
    if prepared_inputs is not None:
        if canonical_inputs(repo, source, candidates, fresh) != prepared_inputs:
            raise ProviderError("entity_resolution_changed_retry", transient=True, retry_after=0)
    binding = repo.one("SELECT model_id FROM model_binding")
    if binding and binding["model_id"] != model_id:
        raise ServiceError("embedding_model_mismatch", 409)
    if not binding:
        repo.insert("model_binding", {"model_id": model_id})
    count = repo.one(
        "SELECT count(*) AS n FROM memory_node WHERE node_type='FACT' AND status IN ('ACTIVE','DISPUTED')"
    )["n"]
    if count + len(candidates) > 10000:
        raise ServiceError("memory_capacity_exceeded", 409)
    if source.get("correction") and len(candidates) != 1:
        raise ServiceError("correction_requires_one_fact", 422)
    events, new_facts = {}, []
    for position, (candidate, vector) in enumerate(zip(candidates, vectors, strict=True)):
        start, end, precision = parse_time(candidate.time_expression, source["sent_at"])
        if candidate.modality == "REPORTED":
            # The statement was recorded now; time_expression continues to qualify its reported content.
            start, end, precision = source["sent_at"], None, "INSTANT"
        if candidate.event_key not in events:
            eid = uuid4()
            events[candidate.event_key] = eid
            repo.insert(
                "memory_node",
                {
                    "id": eid,
                    "source_id": source["id"],
                    "node_type": "EVENT",
                    "canonical_text": "事件",
                    "status": "ACTIVE",
                },
            )
            repo.insert(
                "event",
                {
                    "id": eid,
                    "event_key": candidate.event_key,
                    "happened_from": start,
                    "happened_to": end,
                    "time_precision": precision,
                },
            )
            repo.insert("dependency", {"id": uuid4(), "parent_source_id": source["id"], "child_node_id": eid})
        eid = events[candidate.event_key]
        quotes = [fresh[str(s.source_id)]["text"] for s in candidate.source_spans if s.role == "CONTEXT"]
        subj, u1 = resolve_entity(repo, candidate.subject, source, quotes)
        speaker, u2 = resolve_entity(repo, candidate.speaker, source, quotes)
        obj, u3 = (
            resolve_entity(repo, candidate.object_entity, source, quotes)
            if candidate.object_entity
            else (None, False)
        )
        fid = uuid4()
        slot = hashlib.sha256(
            dumps(
                [str(subj), candidate.predicate, source["project_id"], candidate.modality, str(speaker)]
            ).encode()
        ).hexdigest()
        text = prepared_inputs[0][position] if prepared_inputs is not None else canonical(candidate)
        repo.insert(
            "memory_node", {"id": fid, "source_id": source["id"], "node_type": "FACT", "canonical_text": text}
        )
        valid_from = (start or source["sent_at"]) if candidate.fact_kind == "STATE" else None
        valid_to = end if candidate.fact_kind == "STATE" and precision == "RANGE" else None
        values = {
            "id": fid,
            "subject_entity_id": subj,
            "predicate": candidate.predicate,
            "object_entity_id": obj,
            "object_literal": candidate.object_literal,
            "polarity": candidate.polarity,
            "modality": candidate.modality,
            "speaker_entity_id": speaker,
            "event_id": eid,
            "fact_kind": candidate.fact_kind,
            "base_valid_from": valid_from,
            "base_valid_to": valid_to,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "time_precision": precision,
            "time_expression": candidate.time_expression,
            "slot_key": slot,
            "tokens": frequencies(text),
            "unresolved": u1 or u2 or u3,
        }
        repo.insert("atomic_fact", values, ("tokens",))
        for span in candidate.source_spans:
            repo.insert(
                "evidence",
                {
                    "id": uuid4(),
                    "fact_id": fid,
                    "source_id": span.source_id,
                    "start_pos": span.start,
                    "end_pos": span.end,
                    "quote": span.quote,
                    "role": span.role,
                },
            )
            repo.insert(
                "dependency", {"id": uuid4(), "parent_source_id": span.source_id, "child_node_id": fid}
            )
        repo.insert("dependency", {"id": uuid4(), "parent_node_id": eid, "child_node_id": fid})
        repo.insert("memory_edge", {"id": uuid4(), "src_id": fid, "dst_id": eid, "relation": "IN_EVENT"})
        mention_rejections = bind_mentions(repo, fid, candidate, source, fresh)
        if mention_rejections:
            repo.audit("MENTION_REJECTED", fid, reasons=mention_rejections)
        repo.execute(
            "INSERT INTO embedding(id,tenant_id,subject_id,model_id,vector) VALUES(:id,:t,:s,:m,CAST(:v AS vector))",
            id=fid,
            t=repo.identity.tenant_id,
            s=repo.identity.subject_id,
            m=model_id,
            v=dumps(vector),
        )
        repo.execute("UPDATE memory_node SET status='ACTIVE' WHERE id=:id", id=fid)
        new_facts.append(values)
        if source.get("correction"):
            apply_correction(repo, source, values, source["correction"])
        elif (
            candidate.correction_hint
            and candidate.predicate in REGISTRY
            and (candidate.correction_hint == "RETRACTION" or REGISTRY[candidate.predicate].single_value)
            and not values["unresolved"]
        ):
            previous = repo.rows(
                """SELECT f.id,n.version FROM atomic_fact f JOIN memory_node n USING(id)
                WHERE f.slot_key=:slot AND f.id<>:id AND n.status IN ('ACTIVE','DISPUTED')""",
                slot=slot,
                id=fid,
            )
            if len(previous) == 1:
                apply_correction(
                    repo,
                    source,
                    values,
                    {
                        "target_id": previous[0]["id"],
                        "expected_version": previous[0]["version"],
                        "kind": candidate.correction_hint,
                        "effective_at": start or source["sent_at"],
                    },
                )
        repo.audit("FACT_ACTIVATED", fid)
    recompute(repo)
    repo.execute("UPDATE source_message SET status='ACTIVE' WHERE id=:id", id=source["id"])
    repo.bump()
    return [str(f["id"]) for f in new_facts]

import time
from datetime import datetime, timezone
from uuid import uuid4

from ame.algorithms import bm25, expand_events, fuse, ranked, tokenize
from ame.domain import ServiceError
from ame.storage import dumps


def visible_sql(request, proof_checks=True):
    conditions = [
        "s.deleted_at IS NULL",
        "n.status IN ('ACTIVE','SUPERSEDED','DISPUTED')",
        "(f.fact_kind='EVENT' OR ((f.valid_from IS NULL OR f.valid_from<=:at) AND (f.valid_to IS NULL OR :at<f.valid_to)))",
    ]
    if proof_checks:
        conditions.extend(
            [
                "NOT EXISTS(SELECT 1 FROM evidence ex JOIN source_message sx ON sx.id=ex.source_id WHERE ex.fact_id=f.id AND sx.deleted_at IS NOT NULL)",
                "EXISTS(SELECT 1 FROM evidence ev WHERE ev.fact_id=f.id AND ev.role='SUPPORT')",
            ]
        )
    params = {"at": request.as_of or datetime.now(timezone.utc)}
    for key in ("project_id", "source_app", "conversation_id"):
        value = getattr(request, key)
        if value is not None:
            conditions.append(f"s.{key}=:{key}")
            params[key] = value
    return " AND ".join(conditions), params


JOIN = "atomic_fact f JOIN memory_node n ON n.id=f.id JOIN source_message s ON s.id=n.source_id"


def pack(repo, fact, dense=None, lexical=None, rrf=None, seed=None):
    evidence = repo.rows(
        """SELECT e.id,e.source_id,e.start_pos AS start,e.end_pos AS end,e.quote,e.role,
        s.source_app,s.conversation_id,s.project_id,s.sent_at FROM evidence e JOIN source_message s ON s.id=e.source_id
        WHERE e.fact_id=:id AND s.deleted_at IS NULL ORDER BY e.role DESC,e.start_pos,e.id""",
        id=fact["id"],
    )
    public = {k: v for k, v in fact.items() if k not in {"tokens", "slot_key", "tenant_id", "subject_id"}}
    names = {
        str(e["id"]): e["name"]
        for e in repo.rows(
            "SELECT id,name FROM entity WHERE id=ANY(CAST(:ids AS uuid[]))",
            ids=[
                fact[k] for k in ("subject_entity_id", "object_entity_id", "speaker_entity_id") if fact.get(k)
            ],
        )
    }
    for key, target in (
        ("subject_entity_id", "subject_name"),
        ("object_entity_id", "object_name"),
        ("speaker_entity_id", "speaker_name"),
    ):
        public[target] = names.get(str(fact.get(key)))
    return {
        "fact": public,
        "provenance_status": "VALID",
        "source_spans": evidence,
        "valid_time": {"from": fact["valid_from"], "to": fact["valid_to"]},
        "conflict_status": "DISPUTED" if fact["status"] == "DISPUTED" else "CLEAR",
        "dense_score": dense,
        "bm25_score": lexical,
        "rrf_score": None if seed else rrf,
        "retrieval_reason": "EVENT_CONTEXT" if seed else "RANKED",
        "supporting_path": [str(seed), str(fact["event_id"]), str(fact["id"])] if seed else [],
    }


def retrieve(db, identity, provider, request):
    if request.mode in ("associative", "associative_hopfield"):
        from ame.associative import retrieve_associative

        return retrieve_associative(db, identity, provider, request)
    started = time.perf_counter()
    vector = None
    if request.mode != "lexical_only":
        vector = provider.embed([request.query])[0]
    embedded = time.perf_counter()
    condition, params = visible_sql(request)
    # Repeat if a write/deletion committed between the snapshot and return-time check.
    for attempt in range(3):
        with db.transaction(identity) as r:
            # Tenant sizes are highly skewed; a generic cached plan can pick a quadratic join order.
            r.execute("SET LOCAL plan_cache_mode='force_custom_plan'")
            epoch = r.one("SELECT epoch FROM user_scope")
            if not epoch:
                return {
                    "trace_id": uuid4(),
                    "retrieval_mode": request.mode,
                    "provider_mode": provider.settings.provider,
                    "evidence": [],
                    "timings_ms": {},
                }
            base_condition, _ = visible_sql(request, proof_checks=False)
            rows = r.rows(
                f"SELECT f.*,n.canonical_text,n.status,n.version,s.project_id,s.source_app FROM {JOIN} WHERE {base_condition}",
                **params,
            )
            # Aggregate provenance once, instead of correlated subqueries for each corpus row.
            proof = {
                x["fact_id"]: x
                for x in r.rows("""SELECT e.fact_id,
                min(e.start_pos) FILTER(WHERE e.role='SUPPORT') AS source_position,
                bool_and(s.deleted_at IS NULL AND s.text IS NOT NULL) AS valid,
                bool_or(e.role='SUPPORT') AS supported
                FROM evidence e JOIN source_message s ON s.id=e.source_id GROUP BY e.fact_id""")
            }
            events = {x["id"]: x for x in r.rows("SELECT id,happened_from,happened_to FROM event")}
            facts = {}
            for row in rows:
                p = proof.get(row["id"])
                event = events.get(row["event_id"])
                if p and p["valid"] and p["supported"] and event:
                    facts[row["id"]] = {
                        **row,
                        "source_position": p["source_position"],
                        "happened_from": event["happened_from"],
                        "happened_to": event["happened_to"],
                    }
            dense = {}
            if vector is not None and facts:
                binding = r.one("SELECT model_id FROM model_binding")
                if not binding or binding["model_id"] != db.settings.embedding_id:
                    raise ServiceError("embedding_model_mismatch", 409)
                r.execute("SET LOCAL hnsw.ef_search=100")
                r.execute("SET LOCAL hnsw.iterative_scan='strict_order'")
                sql = f"SELECT f.id,1-(e.vector <=> CAST(:vec AS vector)) AS score FROM {JOIN} JOIN embedding e ON e.id=f.id WHERE {condition} AND e.model_id=:model ORDER BY e.vector <=> CAST(:vec AS vector) LIMIT 50"
                args = {**params, "vec": dumps(vector), "model": db.settings.embedding_id}
                found = r.rows(sql, **args)
                if len(found) < min(50, len(facts)):
                    # Explicit materialized filtered corpus prevents approximate-index reuse.
                    found = r.rows(
                        f"""WITH visible AS MATERIALIZED (SELECT f.id,e.vector FROM {JOIN}
                        JOIN embedding e ON e.id=f.id WHERE {condition} AND e.model_id=:model)
                        SELECT id,1-(vector <=> CAST(:vec AS vector)) AS score FROM visible
                        ORDER BY vector <=> CAST(:vec AS vector),id LIMIT 50""",
                        **args,
                    )
                dense = {x["id"]: x["score"] for x in found if x["id"] in facts}
            lexical = (
                {}
                if request.mode == "dense_only"
                else bm25(tokenize(request.query), {i: f["tokens"] for i, f in facts.items()})
            )
            ids, scores = fuse(ranked(dense), ranked(lexical))
            if request.mode == "hybrid":
                selected, paths = expand_events(ids, facts, request.limit)
            else:
                selected, paths = ids[: request.limit], {}
            evidence = [
                pack(r, facts[i], dense.get(i), lexical.get(i), scores.get(i), paths.get(i)) for i in selected
            ]
        with db.transaction(identity) as r:
            current = r.one("SELECT epoch FROM user_scope")
        if current and current["epoch"] == epoch["epoch"]:
            return {
                "trace_id": uuid4(),
                "retrieval_mode": request.mode,
                "provider_mode": provider.settings.provider,
                "evidence": evidence,
                "timings_ms": {
                    "embedding": (embedded - started) * 1000,
                    "local_retrieval": (time.perf_counter() - embedded) * 1000,
                    "total": (time.perf_counter() - started) * 1000,
                },
            }
    raise ServiceError("concurrent_memory_changes_retry", 409)


def get_memory(db, identity, node_id):
    with db.transaction(identity) as r:
        fact = r.one(
            f"SELECT f.*,n.status,n.version,n.canonical_text FROM {JOIN} WHERE f.id=:id AND s.deleted_at IS NULL AND n.status<>'TOMBSTONED'",
            id=node_id,
        )
        if not fact:
            raise ServiceError("not_found", 404)
        result = pack(r, fact)
        result["revisions"] = r.rows(
            "SELECT id,target_id,replacement_id,kind,effective_at,active FROM revision WHERE target_id=:id OR replacement_id=:id",
            id=node_id,
        )
        return result

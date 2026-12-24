"""Source-bound mentions; association never creates dependency edges."""

from uuid import uuid4

from ame.algorithms import validate_span
from ame.entities import resolve_entity

VERSION = "mentions-v2"


def _insert(repo, fact_id, entity_id, role, evidence, start, end, unresolved, version):
    repo.execute(
        """INSERT INTO fact_entity_mention
      (id,tenant_id,subject_id,fact_id,entity_id,evidence_id,source_id,role,start_pos,end_pos,resolution,extractor_version)
      VALUES(:id,:t,:u,:f,:entity,:ev,:source,:role,:start,:end,:resolution,:version) ON CONFLICT DO NOTHING""",
        id=uuid4(),
        t=repo.identity.tenant_id,
        u=repo.identity.subject_id,
        f=fact_id,
        entity=entity_id,
        ev=evidence["id"],
        source=evidence["source_id"],
        role=role,
        start=start,
        end=end,
        resolution="UNRESOLVED" if unresolved else "RESOLVED",
        version=version,
    )


def bind_mentions(repo, fact_id, candidate, source, sources):
    evidence = repo.rows("SELECT * FROM evidence WHERE fact_id=:f ORDER BY id", f=fact_id)
    rejected = []
    for mention in candidate.entity_mentions:
        original = sources.get(str(mention.source_id))
        if not original or original["deleted_at"] is not None:
            rejected.append("mention_source_unavailable")
            continue
        try:
            start, end = validate_span(original["text"], mention.start, mention.end, mention.quote)
            bound = next(
                (
                    e
                    for e in evidence
                    if e["source_id"] == mention.source_id and e["start_pos"] <= start < end <= e["end_pos"]
                ),
                None,
            )
            if bound is None:
                raise ValueError("mention_outside_evidence")
            quotes = [
                sources[str(s.source_id)]["text"] for s in candidate.source_spans if s.role == "CONTEXT"
            ]
            entity_id, unresolved = resolve_entity(repo, mention.entity, source, quotes)
            _insert(repo, fact_id, entity_id, mention.role, bound, start, end, unresolved, VERSION)
        except ValueError:
            rejected.append("mention_invalid_span")
    backfill_fact(repo, fact_id)
    return rejected


def backfill_fact(repo, fact_id):
    rows = repo.rows(
        """SELECT e.*,s.text,s.deleted_at FROM evidence e JOIN source_message s ON s.id=e.source_id
                        WHERE e.fact_id=:f AND s.deleted_at IS NULL ORDER BY e.id""",
        f=fact_id,
    )
    fact = repo.one("SELECT * FROM atomic_fact WHERE id=:f", f=fact_id)
    for field, role in (
        ("subject_entity_id", "SUBJECT"),
        ("object_entity_id", "OBJECT"),
        ("speaker_entity_id", "SPEAKER"),
    ):
        if not fact[field]:
            continue
        entity = repo.one("SELECT * FROM entity WHERE id=:id", id=fact[field])
        name = entity["name"]
        if not name:
            continue
        for evidence in rows:
            quote = evidence["quote"]
            if quote.count(name) == 1:
                start = evidence["start_pos"] + quote.index(name)
                _insert(
                    repo,
                    fact_id,
                    entity["id"],
                    role,
                    evidence,
                    start,
                    start + len(name),
                    entity["unresolved"],
                    "backfill-v1",
                )
                break


def backfill_batch(db, identity, batch_size=200):
    with db.transaction(identity) as repo:
        repo.lock_scope()
        repo.execute(
            """INSERT INTO graph_backfill(tenant_id,subject_id,version) VALUES(:t,:s,'backfill-v1')
                        ON CONFLICT DO NOTHING""",
            t=identity.tenant_id,
            s=identity.subject_id,
        )
        progress = repo.one("SELECT * FROM graph_backfill WHERE version='backfill-v1'")
        rows = repo.rows(
            """SELECT f.id,n.status FROM atomic_fact f JOIN memory_node n USING(id)
           WHERE (CAST(:cursor AS uuid) IS NULL OR f.id>CAST(:cursor AS uuid)) ORDER BY f.id LIMIT :n""",
            cursor=progress["cursor_id"],
            n=batch_size,
        )
        for row in rows:
            if row["status"] in ("ACTIVE", "SUPERSEDED", "DISPUTED"):
                backfill_fact(repo, row["id"])
        cursor = rows[-1]["id"] if rows else progress["cursor_id"]
        repo.execute(
            "UPDATE graph_backfill SET cursor_id=:c,complete=:done WHERE version='backfill-v1'",
            c=cursor,
            done=len(rows) < batch_size,
        )
        if rows:
            repo.bump()
        return {"processed": len(rows), "cursor": cursor, "complete": len(rows) < batch_size}

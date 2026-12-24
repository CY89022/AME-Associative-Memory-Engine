from uuid import uuid4

from ame.domain import ServiceError
from ame.revision import recompute


def delete_source(db, identity, source_id):
    with db.transaction(identity) as r:
        r.lock_scope()
        source = r.one("SELECT * FROM source_message WHERE id=:id FOR UPDATE", id=source_id)
        if not source:
            raise ServiceError("not_found", 404)
        existing = r.one("SELECT id FROM job WHERE source_id=:id AND kind='PURGE'", id=source_id)
        if existing:
            return {
                "tombstoned": 0,
                "purge_job_id": existing["id"],
                "physical_purge_pending": source["text"] is not None,
            }
        nodes = r.rows(
            """WITH RECURSIVE affected(id) AS (
            SELECT child_node_id FROM dependency WHERE parent_source_id=:id
            UNION SELECT d.child_node_id FROM dependency d JOIN affected a ON d.parent_node_id=a.id
            ) SELECT id FROM affected""",
            id=source_id,
        )
        r.execute("UPDATE source_message SET deleted_at=now(),status='TOMBSTONED' WHERE id=:id", id=source_id)
        r.execute("DELETE FROM fact_entity_mention WHERE source_id=:id", id=source_id)
        for node in nodes:
            r.execute("DELETE FROM fact_entity_mention WHERE fact_id=:id", id=node["id"])
            r.execute(
                "UPDATE memory_node SET status='TOMBSTONED',version=version+1 WHERE id=:id", id=node["id"]
            )
        # Every persisted model artifact may include context: clear and cancel affected work, not just direct jobs.
        jobs = r.rows("SELECT id,source_id,artifacts,status FROM job WHERE kind='INGEST'")
        for job in jobs:
            if job["source_id"] == source_id or str(source_id) in str(job["artifacts"]):
                r.execute(
                    "UPDATE job SET artifacts='{}', lease_token=NULL, lease_until=NULL, status=CASE WHEN status='SUCCEEDED' THEN status ELSE 'CANCELLED' END WHERE id=:id",
                    id=job["id"],
                )
        r.execute("UPDATE revision SET active=false WHERE source_id=:id", id=source_id)
        r.execute(
            """UPDATE memory_node SET status='DISPUTED' WHERE status<>'TOMBSTONED' AND id IN
            (SELECT target_id FROM revision WHERE source_id=:id)""",
            id=source_id,
        )
        jid = uuid4()
        r.insert(
            "job",
            {
                "id": jid,
                "source_id": source_id,
                "kind": "PURGE",
                "artifacts": {"nodes": [str(n["id"]) for n in nodes]},
            },
            ("artifacts",),
        )
        r.audit("SOURCE_TOMBSTONED", source_id, affected=len(nodes))
        r.bump()
        return {"tombstoned": len(nodes), "purge_job_id": jid, "physical_purge_pending": True}


def purge(repo, source_id, node_ids):
    repo.lock_scope()
    for nid in node_ids:
        repo.execute("DELETE FROM embedding WHERE id=:id", id=nid)
        repo.execute("DELETE FROM evidence WHERE fact_id=:id", id=nid)
        repo.execute("DELETE FROM memory_edge WHERE src_id=:id OR dst_id=:id", id=nid)
        repo.execute("UPDATE memory_node SET canonical_text='' WHERE id=:id AND status='TOMBSTONED'", id=nid)
        repo.execute(
            "UPDATE atomic_fact SET object_literal=CASE WHEN object_literal IS NOT NULL THEN '' ELSE NULL END,tokens='{}',time_expression=NULL WHERE id=:id",
            id=nid,
        )
    repo.execute("DELETE FROM evidence WHERE source_id=:id", id=source_id)
    repo.execute(
        "UPDATE source_message SET text=NULL,correction=NULL,status='PURGED' WHERE id=:id", id=source_id
    )
    repo.execute("UPDATE job SET artifacts='{}' WHERE source_id=:id AND kind='INGEST'", id=source_id)
    # Remove unsupported entities without violating retained tombstone references; scrub their names instead.
    repo.execute("""UPDATE entity SET name='',normalized='',aliases='[]',external_id=NULL WHERE id NOT IN (
        SELECT entity_id FROM fact_entity_mention
        UNION
        SELECT subject_entity_id FROM atomic_fact f JOIN memory_node n USING(id) WHERE n.status<>'TOMBSTONED'
        UNION SELECT object_entity_id FROM atomic_fact f JOIN memory_node n USING(id) WHERE n.status<>'TOMBSTONED' AND object_entity_id IS NOT NULL
        UNION SELECT speaker_entity_id FROM atomic_fact f JOIN memory_node n USING(id) WHERE n.status<>'TOMBSTONED')""")
    recompute(repo)
    repo.bump()
    repo.audit("SOURCE_PURGED", source_id)

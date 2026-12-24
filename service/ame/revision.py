from uuid import uuid4

from ame.algorithms import SINGLE_VALUE, overlaps
from ame.domain import ServiceError


def incompatible(a, b):
    av = a.get("object_literal") or str(a.get("object_entity_id"))
    bv = b.get("object_literal") or str(b.get("object_entity_id"))
    return (av == bv and a["polarity"] != b["polarity"]) or (
        a["predicate"] in SINGLE_VALUE and av != bv and a["polarity"] == b["polarity"] == "POSITIVE"
    )


def recompute(repo):
    """Rebuild projections from surviving revision events, never from update timestamps."""
    repo.execute(
        "UPDATE atomic_fact SET valid_from=base_valid_from,valid_to=base_valid_to WHERE id IN (SELECT id FROM memory_node WHERE status<>'TOMBSTONED')"
    )
    repo.execute(
        "UPDATE memory_node SET status='ACTIVE' WHERE node_type='FACT' AND status IN ('ACTIVE','SUPERSEDED','DISPUTED','RETRACTED')"
    )
    revisions = repo.rows("""SELECT r.* FROM revision r JOIN source_message s ON s.id=r.source_id
        JOIN memory_node n ON n.id=r.replacement_id WHERE r.active AND s.deleted_at IS NULL
        AND n.status<>'TOMBSTONED' ORDER BY r.effective_at,r.created_at,r.id""")
    for rev in revisions:
        target = repo.one(
            "SELECT f.*,n.status FROM atomic_fact f JOIN memory_node n USING(id) WHERE f.id=:id",
            id=rev["target_id"],
        )
        if not target or target["status"] == "TOMBSTONED":
            continue
        if rev["kind"] == "RETRACTION":
            repo.execute("UPDATE memory_node SET status='RETRACTED' WHERE id=:id", id=rev["target_id"])
        else:
            repo.execute(
                "UPDATE atomic_fact SET valid_to=LEAST(COALESCE(valid_to,:t),:t) WHERE id=:id",
                t=rev["effective_at"],
                id=rev["target_id"],
            )
            repo.execute(
                "UPDATE memory_node SET status='SUPERSEDED' WHERE id=:id AND status<>'RETRACTED'",
                id=rev["target_id"],
            )
    facts = repo.rows(
        "SELECT f.*,n.status FROM atomic_fact f JOIN memory_node n USING(id) WHERE n.status IN ('ACTIVE','SUPERSEDED') AND f.fact_kind='STATE' AND NOT f.unresolved"
    )
    groups = {}
    for f in facts:
        groups.setdefault(f["slot_key"], []).append(f)
    disputed = set()
    for group in groups.values():
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                if overlaps(a["valid_from"], a["valid_to"], b["valid_from"], b["valid_to"]) and incompatible(
                    a, b
                ):
                    disputed.update((a["id"], b["id"]))
    for fid in disputed:
        repo.execute("UPDATE memory_node SET status='DISPUTED' WHERE id=:id", id=fid)


def apply_correction(repo, source, new_fact, correction):
    target = repo.one(
        "SELECT f.*,n.version,n.status FROM atomic_fact f JOIN memory_node n USING(id) WHERE f.id=:id FOR UPDATE OF n",
        id=correction["target_id"],
    )
    if not target or target["status"] == "TOMBSTONED":
        raise ServiceError("correction_target_not_found", 404)
    if target["version"] != correction["expected_version"]:
        raise ServiceError("version_conflict", 409)
    if new_fact["slot_key"] != target["slot_key"] or new_fact["unresolved"]:
        raise ServiceError("correction_slot_mismatch", 422)
    from datetime import datetime

    effective = correction["effective_at"]
    if isinstance(effective, str):
        effective = datetime.fromisoformat(effective)
    if correction["kind"] == "STATE_CHANGE":
        if target["fact_kind"] != "STATE" or (
            target["base_valid_from"] and effective < target["base_valid_from"]
        ):
            raise ServiceError("invalid_state_change_time", 422)
        repo.execute(
            "UPDATE atomic_fact SET base_valid_from=:t,valid_from=:t WHERE id=:id",
            t=effective,
            id=new_fact["id"],
        )
    repo.insert(
        "revision",
        {
            "id": uuid4(),
            "target_id": target["id"],
            "replacement_id": new_fact["id"],
            "source_id": source["id"],
            "kind": correction["kind"],
            "effective_at": effective,
        },
    )
    repo.execute("UPDATE memory_node SET version=version+1 WHERE id=:id", id=target["id"])
    repo.audit("CORRECTION", target["id"], new_id=str(new_fact["id"]), kind=correction["kind"])

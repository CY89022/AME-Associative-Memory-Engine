from uuid import uuid4

from ame.algorithms import normalize_name

PRONOUNS = {"他", "她", "它", "那里", "这个项目", "这个任务", "他们"}


def resolve_entity(repo, mention, source, context_quotes=(), *, persist=True):
    is_self = mention.name in {"我", "本人", "用户"} and source["role"] == "user"
    name = "用户" if is_self else mention.name
    external = f"user:{repo.identity.subject_id}" if is_self else None
    # External IDs emitted by a model are untrusted and deliberately not authoritative.
    scope = (
        "global"
        if is_self or mention.kind == "CONCEPT"
        else (source.get("project_id") or f"conversation:{source['conversation_id']}")
    )
    unresolved = False
    if name in PRONOUNS:
        # An asserted antecedent alone is not proof of uniqueness. Only resolve
        # one already grounded entity in the complete cited context sources.
        candidates = repo.rows(
            "SELECT * FROM entity WHERE kind=:k AND scope_key=:s AND NOT unresolved",
            k=mention.kind,
            s=scope,
        )
        grounded = [
            e
            for e in candidates
            if any(e["name"] in q or any(a in q for a in e.get("aliases", [])) for q in context_quotes)
        ]
        if (
            len(grounded) == 1
            and mention.antecedent
            and normalize_name(mention.antecedent)
            in {
                grounded[0]["normalized"],
                *grounded[0].get("aliases", []),
            }
        ):
            return grounded[0]["id"], False
        unresolved = True
    normalized = normalize_name(name)
    if external:
        found = repo.rows("SELECT * FROM entity WHERE external_id=:e", e=external)
    elif unresolved:
        found = []
    else:
        found = repo.rows(
            "SELECT * FROM entity WHERE kind=:k AND scope_key=:s AND NOT unresolved AND (normalized=:n OR aliases @> CAST(:a AS jsonb))",
            k=mention.kind,
            s=scope,
            n=normalized,
            a=__import__("json").dumps([normalized]),
        )
    if len(found) == 1:
        return found[0]["id"], False
    if len(found) > 1:
        unresolved = True
    if not persist:
        return None, unresolved
    entity_id = uuid4()
    repo.insert(
        "entity",
        {
            "id": entity_id,
            "kind": mention.kind,
            "name": name,
            "normalized": normalized,
            "scope_key": scope,
            "external_id": external,
            "unresolved": unresolved,
        },
    )
    return entity_id, unresolved

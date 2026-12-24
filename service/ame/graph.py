"""Bounded query-time projection; full eligible row sums precede pruning."""

from dataclasses import dataclass

from ame.associative_math import ProjectedEdge


@dataclass
class LocalGraph:
    fact_ids: list
    edges: list
    truncated_reasons: list


def load_local_graph(repo, facts, candidates, seeds, depth=3, node_cap=500, edge_cap=5000, fanout=20):
    nodes = list(candidates)
    included = set(nodes)
    frontier = list(seeds)
    visited, edges, truncated = set(), [], set()
    base_rank = {str(i): rank for rank, i in enumerate(candidates)}
    for _ in range(depth):
        frontier = [i for i in frontier if i not in visited and facts[i]["status"] != "DISPUTED"]
        if not frontier:
            break
        # Explicit visibility arrays include proof/time/project/app/session filters from the same snapshot.
        rows = repo.rows(
            """WITH visible AS MATERIALIZED (
          SELECT f.id,f.event_id,f.unresolved,n.status,s.sent_at
          FROM atomic_fact f JOIN memory_node n USING(id) JOIN source_message s ON s.id=n.source_id
          WHERE f.id=ANY(CAST(:visible AS uuid[]))
        ), pairs AS (
          SELECT a.id AS src,b.id AS dst,1.0::float8 AS weight,
            jsonb_build_object('relation','SAME_EVENT','event_id',a.event_id) AS witness
          FROM visible a JOIN visible b ON a.event_id=b.event_id AND a.id<>b.id
          WHERE a.id=ANY(CAST(:frontier AS uuid[])) AND a.status<>'DISPUTED'
          UNION ALL
          SELECT a.id,b.id,0.55::float8,
            jsonb_build_object('relation','SHARED_ENTITY','entity_id',ma.entity_id,
              'mention_ids',jsonb_build_array(ma.id,mb.id))
          FROM visible a JOIN fact_entity_mention ma ON ma.fact_id=a.id
          JOIN entity ent ON ent.id=ma.entity_id
          JOIN fact_entity_mention mb ON mb.entity_id=ma.entity_id AND mb.fact_id<>ma.fact_id
          JOIN visible b ON b.id=mb.fact_id
          WHERE a.id=ANY(CAST(:frontier AS uuid[])) AND a.status<>'DISPUTED'
            AND NOT a.unresolved AND NOT b.unresolved AND NOT ent.unresolved
            AND ent.external_id IS NULL AND ma.resolution='RESOLVED' AND mb.resolution='RESOLVED'
        ), combined AS (
          SELECT src,dst,max(weight) AS raw_weight,jsonb_agg(DISTINCT witness) AS witnesses
          FROM pairs GROUP BY src,dst
        ), ordered AS (
          SELECT c.*,sum(raw_weight) OVER(PARTITION BY src) AS full_weight,
            count(*) OVER(PARTITION BY src) AS degree,
            row_number() OVER(PARTITION BY src ORDER BY raw_weight DESC,
              COALESCE(CAST(:ranks AS jsonb)->>dst::text,'999999')::int,
              v.sent_at DESC,dst) AS rn
          FROM combined c JOIN visible v ON v.id=c.dst
        ) SELECT * FROM ordered WHERE rn<=:fanout ORDER BY src,rn""",
            visible=list(facts),
            frontier=frontier,
            ranks=__import__("json").dumps(base_rank),
            fanout=fanout,
        )
        by_src = {i: [] for i in frontier}
        for row in rows:
            by_src[row["src"]].append(row)
        next_frontier = []
        for src in frontier:
            visited.add(src)
            for row in by_src[src]:
                if row["degree"] > fanout:
                    truncated.add("fanout")
                dst = row["dst"]
                if len(edges) >= edge_cap:
                    truncated.add("edge_cap")
                    continue
                if dst not in included:
                    if len(nodes) >= node_cap:
                        truncated.add("node_cap")
                        continue
                    nodes.append(dst)
                    included.add(dst)
                witnesses = sorted(
                    row["witnesses"], key=lambda w: __import__("json").dumps(w, sort_keys=True)
                )
                relation = "SAME_EVENT" if row["raw_weight"] == 1 else "SHARED_ENTITY"
                edges.append(
                    ProjectedEdge(
                        src,
                        dst,
                        relation,
                        row["raw_weight"],
                        row["raw_weight"] / max(1, row["full_weight"]),
                        witnesses,
                    )
                )
                if dst not in visited and dst not in next_frontier:
                    next_frontier.append(dst)
        frontier = sorted(next_frontier, key=lambda i: (base_rank.get(str(i), 999999), str(i)))
    return LocalGraph(nodes, edges, sorted(truncated))

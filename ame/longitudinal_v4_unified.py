"""Unified V4. Offline evaluation using read-only vector banks."""

from __future__ import annotations

import argparse
import itertools
import math
import platform
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ame.algorithms import bm25, fuse, ranked
from ame.locomo_plasticity import (
    CACHE_FILES,
    anchored_entities,
    choose_noise,
    load_cache,
    objective,
    turn_times,
)
from ame.longitudinal_runtime import seed_distribution
from ame.longitudinal_v4_closed import (
    ALPHAS,
    DEFAULT_CACHE,
    K_BUDGET,
    PROBE_KINDS,
    Q_SCALE,
    RETRIEVAL_METHODS,
    ROOT,
    SEED_CLOSED,
    SEED_LEGACY_B,
    STATE_METHODS,
    ClosedProbe,
    ClusterGraph,
    RelationMeta,
    all_blueprints,
    digest_str,
    dump_json,
    guard,
    load_vector_cache,
    paired_inference,
    rng_closed,
    rng_legacy_b,
    sha256_file,
    words,
    write_exclusive,
)
from ame.longitudinal_v4_retrieval import CELLS, LOCO, Index, Probe, evaluate
from ame.longitudinal_v4_state import (
    SCALES,
    WINDOW,
    DiscreteWindow,
    HebbianDualTrack,
    LayeredAbelianState,
    Record,
    Revisions,
    choice,
    state_trial,
)

LOCK_PATH = ROOT / "docs/longitudinal-v4-unified-lock.json"
DEFAULT_OUT = ROOT / "results/longitudinal-v4-unified"
CODE_FILES = (
    "docs/longitudinal-v4-unified-protocol.md",
    "ame/longitudinal_v4_unified.py",
    "ame/longitudinal_v4_llm.py",
    "ame/longitudinal_v4_closed.py",
    "ame/longitudinal_v4_retrieval.py",
    "ame/longitudinal_v4_state.py",
    "ame/config.py",
    "ame/algorithms.py",
    "ame/longitudinal_runtime.py",
    "ame/locomo_plasticity.py",
    "ame/plasticity.py",
    "tests/test_longitudinal_v4_unified.py",
)
MODES = ("filter", "window_scan", "indexed")


class WindowedAbelianState(Revisions):
    """One chronological queue. A repair moves the original slot, never its date."""

    def __init__(self, tau=30, scale=5, sign_only=True):
        super().__init__()
        self.tau, self.scale, self.sign_only = tau, round(scale * Q_SCALE), sign_only
        self.index, self.timeline, self.sums = {}, deque(), Counter()
        self.now = -math.inf

    def _advance(self, now):
        if now < self.now:
            raise ValueError("nonmonotone update")
        self.now = now
        count = 0
        while self.timeline and self.timeline[0][0] < now - self.tau:
            day, key = self.timeline.popleft()
            rec = self.index.get(key)
            if rec and rec[1] == day:
                self.sums[rec[0]] -= rec[2]
            count += 1
        return count

    def add(self, source, edge, day, value):
        if source in self.index:
            raise ValueError("duplicate source")
        self._advance(day)
        q = round(Q_SCALE * ((1 if value > 0 else -1 if value < 0 else 0) if self.sign_only else value))
        self.index[source] = (edge, day, q)
        self.timeline.append((day, source))
        self.sums[edge] += q

    def move(self, source, edge, now):
        expired = self._advance(now)
        old, day, q = self.index.pop(source)
        active = day >= now - self.tau
        if active:
            self.sums[old] -= q
        if edge is not None:
            self.index[source] = (edge, day, q)
            if active:
                self.sums[edge] += q
        return dict(lookup_steps=1, evicted_expired=expired, active_subtractions=int(active))

    def remove(self, source, now):
        return self.move(source, None, now)

    def raw_sum(self, edge, now):
        if now < self.now:
            return sum(q for e, d, q in self.index.values() if e == edge and now - self.tau <= d <= now)
        self._advance(now)
        return self.sums[edge]

    def weight(self, edge, now):
        return min(1.0, max(0.0, self.raw_sum(edge, now) / self.scale))

    def totals(self, now):
        self._advance(now)
        return {e: q for e, q in self.sums.items() if q}


def choice_unclipped_tiebreak(state, now):
    if isinstance(state, WindowedAbelianState) and state.current() is None:
        return max(range(4), key=lambda i: state.raw_sum(i, now))
    return choice(state, now)


def genesis(rows, deleted=()):
    """Independent exhaustive discovery, direct integer reference at observation time."""
    bindings, sums = {}, Counter()
    checks = 0
    for i, r in enumerate(rows):
        if r.declaration:
            continue
        pool = []
        for j in range(max(0, i - WINDOW), i):
            checks += 1
            if j not in deleted and rows[j].declaration and rows[j].alias == r.alias:
                pool.append(j)
        if pool:
            winner = max(pool, key=lambda j: (rows[j].confidence, j))
            bindings[i] = winner
            if i >= len(rows) - 1 - 128:
                sums[rows[winner].entity, r.destination] += round(Q_SCALE * (r.confidence / 10))
    return bindings, dict(sums), checks


class IndexedDisambiguator:
    def __init__(self, rows):
        self.rows, self.deleted = rows, set()
        self.state = WindowedAbelianState(128, scale=1, sign_only=False)
        self.bindings, self.candidates, self.reverse = {}, {}, defaultdict(set)
        aliases = defaultdict(deque)
        for i, r in enumerate(rows):
            pool = aliases[r.alias]
            while pool and pool[0] < i - WINDOW:
                pool.popleft()
            if r.declaration:
                pool.append(i)
                continue
            ordered = sorted(pool, key=lambda j: (-rows[j].confidence, -j))
            self.candidates[i] = ordered
            for j in ordered:
                self.reverse[j].add(i)
            if ordered:
                self.bindings[i] = ordered[0]
                self.state.add(i, (rows[ordered[0]].entity, r.destination), i, r.confidence / 10)

    @property
    def sums(self):
        return self.state.totals(len(self.rows) - 1)

    def retract(self, decl_pos, mode="indexed"):
        if mode not in MODES or decl_pos in self.deleted or not self.rows[decl_pos].declaration:
            raise ValueError("invalid retraction")
        self.deleted.add(decl_pos)
        positions = set()
        inspected = live = 0
        for i in sorted(self.reverse.get(decl_pos, ())):
            if self.bindings.get(i) != decl_pos:
                continue
            del self.bindings[i]
            best = None
            if mode != "filter":
                positions.add(i)
                pool = self.candidates[i] if mode == "indexed" else range(i - 1, max(-1, i - WINDOW - 1), -1)
                for j in pool:
                    inspected += 1
                    if j in self.deleted:
                        continue
                    live += 1
                    positions.add(j)
                    if mode == "indexed":
                        best = j
                        break
                    r = self.rows[j]
                    if r.declaration and r.alias == self.rows[i].alias:
                        if best is None or r.confidence > self.rows[best].confidence:
                            best = j
            if best is None:
                self.state.remove(i, len(self.rows) - 1)
            else:
                self.bindings[i] = best
                edge = (self.rows[best].entity, self.rows[i].destination)
                self.state.move(i, edge, len(self.rows) - 1)
        return dict(positions=len(positions), checks_including_tombstones=inspected, checks_live=live)


def repair_story(true_id, bad_id, ticket):
    rows = [Record(0, True, 0, 7, 0), Record(0, True, 1, 9, 0), Record(0, False, 0, 10, 2)]
    ids = [true_id, bad_id, ticket]

    def edges(sums):
        return {(ids[v], ids[u]): 0.75 * min(1, q / Q_SCALE) for (u, v), q in sums.items()}

    expected, sums, _ = genesis(rows, {1})
    graphs = {}
    for mode in ("indexed", "filter"):
        engine = IndexedDisambiguator(rows)
        assert engine.bindings == {2: 1} and (ticket, bad_id) in edges(engine.sums)
        engine.retract(1, mode)
        graphs[mode] = edges(engine.sums)
        if mode == "indexed":
            assert engine.bindings == expected and graphs[mode] == edges(sums)
        else:
            assert not graphs[mode]
    return graphs


def stable_seeds(index, text, vector, docs):
    # BM25 accumulates a set of terms. Fix summation order across hash seeds.
    lex = Counter()
    for token in sorted(set(words(text))):
        lex.update(bm25([token], docs))
    dense = dict(zip(index.ids, (index.vectors @ vector).tolist(), strict=True))
    base, fused = fuse(ranked(dense, 50), ranked(lex, 50))
    seed = seed_distribution(
        index.ids, base, fused, dense, lex, {"seed_strategy": "sharpened_top3", "seed_budget": 3}
    )
    seen = set(base)
    tail = ranked(dense, len(dense))
    return (
        seed,
        base + [i for i in tail if i not in seen],
        tail,
        ranked({i: lex[i] for i in index.ids}, len(dense)),
    )


class DialogueIndex(Index):
    def seeds(self, text, vector, mask):
        assert not mask
        return stable_seeds(self, text, vector, self.docs[False])[:2]


def instantiate_cluster(
    bp: dict, vec_bank: dict[str, np.ndarray]
) -> tuple[ClusterGraph, ClusterGraph, list[ClosedProbe]]:
    """Build both the Rediscovery-repaired graph and the Filter-Only graph for a cluster."""
    cid = bp["cluster_id"]
    query_now = 64.0
    docs: dict[str, tuple[str, np.ndarray]] = {}
    base_edges: dict[tuple[str, str], float] = {}
    bay_nodes: dict[str, str] = {}
    node_to_bay: dict[str, str] = {}
    relations: dict[str, list[RelationMeta]] = defaultdict(list)

    kinds, versions, audit = {}, {}, []

    def add_doc(key: str, text: str) -> str:
        sid = digest_str(f"{cid}/{key}")[:16]
        assert sid not in docs
        kinds[sid] = key.split("/")[0]
        docs[sid] = (text, vec_bank[digest_str(text)])
        return sid

    def link(a: str, b: str, w: float) -> None:
        if a != b:
            base_edges[a, b] = base_edges[b, a] = max(w, base_edges.get((a, b), 0.0))

    req_ids: dict[str, str] = {}
    for p, lim in bp["protos"].items():
        req_ids[p] = add_doc(f"req/{p}", f"Operational protocol {p} requires safety limit {lim}.")

    # Distractor bays
    for d in bp["distractors"]:
        bay, sig = d["bay"], d["signal"]
        obs_id = add_doc(f"obs/{bay}", f"At facility {bay}, sensor telemetry observed anomaly {sig}.")
        bay_nodes[bay] = obs_id
        node_to_bay[obs_id] = bay

        st_win = WindowedAbelianState(tau=30.0, scale=5.0, sign_only=True)
        first_seen: dict[str, float] = {}
        last_seen: dict[str, float] = {}
        for idx, (day, p, val) in enumerate(d["reports"]):
            st_win.add(f"{bay}/{idx}", p, day, val)
            first_seen.setdefault(p, float(day))
            last_seen[p] = float(day)

        for p, f_day in sorted(first_seen.items()):
            rel_id = add_doc(
                f"rel/{bay}/{p}",
                f"Operations log for facility {bay} recorded active usage of protocol {p}.",
            )
            node_to_bay[rel_id] = bay
            w_val = st_win.weight(p, query_now)
            raw_val = st_win.raw_sum(p, query_now)
            link(obs_id, rel_id, 0.55 + 0.45 * w_val)
            link(rel_id, req_ids[p], 0.55)
            relations[bay].append(
                RelationMeta(rel_id, bay, p, req_ids[p], f_day, last_seen[p], raw_val, w_val)
            )

        tkt_id = add_doc(
            f"tkt/{d['tkt']}",
            f"Incident ticket {d['tkt']} escalated recurring fault alerts on unit {d['unit']}.",
        )
        reg_id = add_doc(
            f"reg/{d['unit']}",
            f"Asset registry record confirmed unit {d['unit']} is deployed inside facility {bay}.",
        )
        link(tkt_id, reg_id, 0.75)
        link(reg_id, obs_id, 0.75)

    # Primary stories + competitive alias disambiguation & retraction
    repaired_extra_edges: dict[tuple[str, str], float] = {}
    filter_only_extra_edges: dict[tuple[str, str], float] = {}
    probes: list[ClosedProbe] = []

    for st in bp["stories"]:
        bay, sig = st["bay"], st["signal"]
        obs_id = add_doc(f"obs/{bay}", f"At facility {bay}, sensor telemetry observed anomaly {sig}.")
        bay_nodes[bay] = obs_id
        node_to_bay[obs_id] = bay

        st_win = WindowedAbelianState(tau=30.0, scale=5.0, sign_only=True)
        first_seen = {}
        last_seen = {}
        all_reps = st["early_reports"] + st["recent_reports"]
        for idx, (day, p, val) in enumerate(all_reps):
            st_win.add(f"{bay}/r{idx}", p, day, val)
            first_seen.setdefault(p, float(day))
            last_seen[p] = float(day)

        # Apply and withdraw temporary hard override to verify non-destructive revision layering
        st_win.override(f"{bay}/h_temp", st["hard_temp"])
        assert st_win.current() == st["hard_temp"]
        st_win.undo(f"{bay}/h_temp")
        assert st_win.current() is None

        rel_by_proto: dict[str, str] = {}
        for p in st["candidates"]:
            if p not in first_seen:
                continue
            rel_id = add_doc(
                f"rel/{bay}/{p}",
                f"Operations log for facility {bay} recorded active usage of protocol {p}.",
            )
            rel_by_proto[p] = rel_id
            node_to_bay[rel_id] = bay
            w_val = st_win.weight(p, query_now)
            raw_val = st_win.raw_sum(p, query_now)
            link(obs_id, rel_id, 0.55 + 0.45 * w_val)
            link(rel_id, req_ids[p], 0.55)
            relations[bay].append(
                RelationMeta(rel_id, bay, p, req_ids[p], first_seen[p], last_seen[p], raw_val, w_val)
            )

        # 2-hop current chain
        tkt_cur_id = add_doc(
            f"tkt/{st['tkt_cur']}",
            f"Incident ticket {st['tkt_cur']} escalated recurring fault alerts on unit {st['unit_cur']}.",
        )
        reg_cur_id = add_doc(
            f"reg/{st['unit_cur']}",
            f"Asset registry record confirmed unit {st['unit_cur']} is deployed inside facility {bay}.",
        )
        link(tkt_cur_id, reg_cur_id, 0.75)
        link(reg_cur_id, obs_id, 0.75)

        # 2-hop competitive disambiguation + retraction of high-confidence wrong declaration
        decl_true_id = add_doc(
            f"decl_true/{st['alias_ret']}",
            f"Field inspection note registered sensor tag {st['alias_ret']} under facility {bay}.",
        )
        bad_id = add_doc(
            f"decl_bad/{st['alias_ret']}",
            f"Override registry entry assigned sensor tag {st['alias_ret']} under facility {st['wrong_bay']}.",
        )
        tkt_ret_id = add_doc(
            f"tkt/{st['tkt_ret']}",
            f"Incident ticket {st['tkt_ret']} reported critical fault telemetry from sensor tag {st['alias_ret']}.",
        )
        link(decl_true_id, obs_id, 0.75)
        derived = repair_story(decl_true_id, bad_id, tkt_ret_id)
        repaired_extra_edges.update(derived["indexed"])
        filter_only_extra_edges.update(derived["filter"])
        audit.append(
            dict(
                ticket=tkt_ret_id,
                initial=bad_id,
                repaired=list(derived["indexed"])[0][1],
                filter_edges=len(derived["filter"]),
                genesis_equal=True,
            )
        )
        del docs[bad_id], kinds[bad_id]

        p_curr = st["p_curr"]
        p_orig = st["p_orig"]
        sid = st["story_id"]

        probes.append(
            ClosedProbe(
                qid=f"{sid}/1hop_current",
                cluster=cid,
                kind="1hop_current",
                temporal="current",
                text=f"Which operational restriction currently applies to anomaly {sig}?",
                gold_slots=((obs_id,), (rel_by_proto[p_curr],), (req_ids[p_curr],)),
                anchor_bay=bay,
                entry_node=obs_id,
            )
        )
        probes.append(
            ClosedProbe(
                qid=f"{sid}/2hop_current",
                cluster=cid,
                kind="2hop_current",
                temporal="current",
                text=(
                    f"For incident ticket {st['tkt_cur']}, which operational restriction "
                    f"currently governs the affected facility?"
                ),
                gold_slots=((tkt_cur_id,), (reg_cur_id,), (rel_by_proto[p_curr],), (req_ids[p_curr],)),
                anchor_bay=bay,
                entry_node=tkt_cur_id,
            )
        )
        probes.append(
            ClosedProbe(
                qid=f"{sid}/1hop_original",
                cluster=cid,
                kind="1hop_original",
                temporal="original",
                text=(
                    f"Which original operational restriction initially applied to anomaly {sig} "
                    f"before later changes?"
                ),
                gold_slots=((obs_id,), (rel_by_proto[p_orig],), (req_ids[p_orig],)),
                anchor_bay=bay,
                entry_node=obs_id,
            )
        )
        probes.append(
            ClosedProbe(
                qid=f"{sid}/2hop_retracted",
                cluster=cid,
                kind="2hop_retracted",
                temporal="current",
                text=(
                    f"After registry retraction, which operational restriction currently governs "
                    f"incident ticket {st['tkt_ret']}?"
                ),
                gold_slots=((tkt_ret_id,), (decl_true_id,), (rel_by_proto[p_curr],), (req_ids[p_curr],)),
                anchor_bay=bay,
                entry_node=tkt_ret_id,
            )
        )

    repaired_edges = {**base_edges, **repaired_extra_edges}
    filter_edges = {**base_edges, **filter_only_extra_edges}
    g_repaired = ClusterGraph(docs, repaired_edges, bay_nodes, node_to_bay, relations)
    g_filter = ClusterGraph(docs, filter_edges, bay_nodes, node_to_bay, relations)
    for rels in relations.values():
        for r in rels:
            versions[r.rel_id] = dict(
                first_day=r.first_day, last_day=r.last_day, active_reports=r.win_raw // Q_SCALE
            )
    g_repaired.records = {i: dict(doc_id=i, text=t, **versions.get(i, {})) for i, (t, _) in docs.items()}
    g_repaired.kinds, g_repaired.audit = kinds, audit
    return g_repaired, g_filter, probes


def evaluate_probe(
    g_rep: ClusterGraph,
    g_flt: ClusterGraph,
    probe: ClosedProbe,
    q_vec: np.ndarray,
    alpha: float,
) -> dict:
    seed, base, dense, lexical = stable_seeds(g_rep, probe.text, q_vec, g_rep.lex_docs)
    n_vec, g_vec = g_rep.score(seed, alpha)
    _, g_flt_vec = g_flt.score(seed, alpha)

    rank = {sid: idx for idx, sid in enumerate(base)}
    n_scores = dict(zip(g_rep.ids, n_vec.tolist(), strict=True))
    g_scores = dict(zip(g_rep.ids, g_vec.tolist(), strict=True))
    gf_scores = dict(zip(g_flt.ids, g_flt_vec.tolist(), strict=True))

    n_ord = sorted(g_rep.ids, key=lambda x: (-round(n_scores[x], 14), rank[x], x))
    g_ord = sorted(g_rep.ids, key=lambda x: (-round(g_scores[x], 14), rank[x], x))
    gf_ord = sorted(g_flt.ids, key=lambda x: (-round(gf_scores[x], 14), rank[x], x))

    selected = {
        "NF": n_ord[:K_BUDGET],
        "NC": g_rep.assemble_local(n_ord, n_scores, probe.temporal, use_time=True, latest_single=False),
        "GF": g_ord[:K_BUDGET],
        "GC": g_rep.assemble_local(g_ord, g_scores, probe.temporal, use_time=True, latest_single=False),
        "GC_NoTime": g_rep.assemble_local(
            g_ord, g_scores, probe.temporal, use_time=False, latest_single=False
        ),
        "GC_Latest1": g_rep.assemble_local(
            g_ord, g_scores, probe.temporal, use_time=True, latest_single=True
        ),
        "GC_FilterOnly": g_flt.assemble_local(
            gf_ord, gf_scores, probe.temporal, use_time=True, latest_single=False
        ),
    }

    relevant = set(itertools.chain.from_iterable(probe.gold_slots))
    hits = {}
    outside = {}
    for m, ids in selected.items():
        if len(ids) != K_BUDGET or len(set(ids)) != K_BUDGET:
            raise AssertionError(f"Invalid budget for {m}: {ids}")
        s_ids = set(ids)
        hits[m] = int(all(not s_ids.isdisjoint(slot) for slot in probe.gold_slots))
        outside[m] = len(s_ids - relevant) / K_BUDGET

    return {
        "question": probe.text,
        "entry_node": probe.entry_node,
        "entry_rrf_rank": base.index(probe.entry_node) + 1,
        "entry_bm25_rank": lexical.index(probe.entry_node) + 1,
        "entry_dense_rank": dense.index(probe.entry_node) + 1,
        "rrf_top3_categories": [g_rep.kinds[i] for i in base[:3]],
        "gc_root": g_ord[0],
        "gc_root_kind": g_rep.kinds[g_ord[0]],
        "entry_score": g_scores[probe.entry_node],
        "root_score": g_scores[g_ord[0]],
        "records": {
            i: g_rep.records[i]
            for i in sorted(set(itertools.chain(*selected.values())) | relevant | set(base[:3]))
        },
        "answer": g_rep.records[probe.gold_slots[-1][0]]["text"].split()[-1].rstrip("."),
        "cluster": probe.cluster,
        "query": probe.qid,
        "kind": probe.kind,
        "temporal": probe.temporal,
        "alpha": alpha,
        "gold": probe.gold_slots,
        "seeds": base[:3],
        "selected": selected,
        "hits": hits,
        "outside": outside,
    }


# ============================================================================
# 4. Module B: 4-Way Conflict Recovery, O(1) Infinite-Horizon Cost & Rediscovery
# ============================================================================
STATE_FACTORIES = {
    "DiscreteWindow": DiscreteWindow,
    "HebbianDualTrack": HebbianDualTrack,
    "LayeredAbelianState": LayeredAbelianState,
    "WindowedAbelianState": WindowedAbelianState,
}


def eval_conflict_4way(split: str, idx: int, method: str, tau: int) -> dict:
    log, j, target, alt, nested, noise = state_trial(split, idx)
    s = STATE_FACTORIES[method](tau)
    oracle = STATE_FACTORIES[method](tau)
    for event in log[:j]:
        s.add(*event)
    t_pre = log[j - 1][2]
    pre = choice_unclipped_tiebreak(s, t_pre)
    s.override("h1", alt)
    overlap = s.weight(alt, t_pre) > 0
    conflict_positive = s.weight(target, t_pre) > 0
    stale = int(choice_unclipped_tiebreak(s, t_pre) == target)
    fixed = [choice_unclipped_tiebreak(s, t_pre) == alt]
    for event in log[j:]:
        s.add(*event)
    for event in log:
        oracle.add(*event)
    end = log[-1][2] + 2
    fixed.append(choice_unclipped_tiebreak(s, end) == alt)
    stale += int(choice_unclipped_tiebreak(s, end) == target)
    s.override("h2", nested)
    fixed.append(choice_unclipped_tiebreak(s, end) == nested)
    s.undo("h2")
    fixed.append(choice_unclipped_tiebreak(s, end) == alt)
    s.undo("h1")
    equal = all(s.weight(k, end).hex() == oracle.weight(k, end).hex() for k in range(4))
    pred = choice_unclipped_tiebreak(s, end)
    return {
        "cluster": str(idx),
        "method": method,
        "tau": tau,
        "noise": noise,
        "pre": int(pre == target),
        "target": target,
        "prior_prediction": pre,
        "mask_ok": sum(fixed),
        "stale": stale,
        "conflict_positive": conflict_positive,
        "overlap": overlap,
        "restored": bool(equal and pred == choice_unclipped_tiebreak(oracle, end)),
        "prediction": pred,
        "recovery": int(pred == target),
    }


def eval_single_item_cost_4way(n: int, rep: int):
    r = rng_legacy_b(f"latency/{n}/{rep}")
    events = [(str(j), 0, j * 30 / n, r.choice([1.0, 0.35, -0.35, -1.0])) for j in range(n)]
    removed = r.randrange(n)
    methods = list(STATE_METHODS)
    if rep % 2:
        methods.reverse()
    for name in methods:
        s = STATE_FACTORIES[name](30)
        for ev in events:
            s.add(*ev)
        t0 = perf_counter_ns()
        scanned = s.remove(str(removed), 30.0)
        measured = s.weight(0, 30.0)
        elapsed = perf_counter_ns() - t0
        live = events[:removed] + events[removed + 1 :]

        if name == "LayeredAbelianState":
            actual = s.inner(0, 30.0)
            ref = math.fsum(v * math.exp((t - 30) / 30) for _, _, t, v in live)
            expected = max(0.0, min(1.0, ref / 4))
            exact = actual.hex() == ref.hex()
            err = abs(actual - ref)
        elif name == "WindowedAbelianState":
            actual_int = s.raw_sum(0, 30.0)
            rebuilt = WindowedAbelianState(30)
            for ev in live:
                rebuilt.add(*ev)
            ref_int = rebuilt.raw_sum(0, 30.0)
            expected = rebuilt.weight(0, 30.0)
            exact = actual_int == ref_int
            err = abs(actual_int - ref_int) / Q_SCALE
        else:
            rebuilt = STATE_FACTORIES[name](30)
            for ev in live:
                rebuilt.add(*ev)
            expected = rebuilt.weight(0, 30.0)
            exact = measured.hex() == expected.hex()
            err = abs(measured - expected)

        yield (
            {
                "n": n,
                "rep": rep,
                "method": name,
                "scanned": scanned["lookup_steps"] + scanned["evicted_expired"]
                if isinstance(scanned, dict)
                else scanned,
                "operations": scanned,
                "removed": removed,
                "error": float(err),
                "weight_error": float(abs(measured - expected)),
                "exact": bool(exact),
                "within": bool(err <= 1e-12),
            },
            elapsed,
        )


def eval_long_horizon_stress() -> dict:
    """Test horizon T = 25,000 days (where fixed-origin exp(+T/30) overflows float64 at T~21,300)."""
    horizon_days = 25000.0
    st = WindowedAbelianState(tau=30.0, scale=5.0, sign_only=False)
    r = rng_closed("long_horizon_25000")
    events = []
    day = 0.0
    for idx in range(2500):
        day += r.uniform(5.0, 15.0)
        val = r.choice([1.0, 0.35, -0.35, -1.0])
        events.append((f"ev{idx}", 0, day, val))

    events = [(k, e, t * (horizon_days - 1) / day, v) for k, e, t, v in events]
    for ev in events:
        st.add(*ev)
    now = horizon_days
    assert now > horizon_days * 0.9
    # Retract one recent window event and one ancient expired event
    recent_idx = len(events) - 2
    ancient_idx = 5
    sc1 = st.remove(f"ev{recent_idx}", now)
    sc2 = st.remove(f"ev{ancient_idx}", now)

    oracle = WindowedAbelianState(tau=30.0, scale=5.0, sign_only=False)
    for idx, ev in enumerate(events):
        if idx not in {recent_idx, ancient_idx}:
            oracle.add(*ev)

    return {
        "first_overflow_day": math.floor(30 * (math.log(sys.float_info.max) - 48 * math.log(2))) + 1,
        "final_day": round(now, 3),
        "total_events": len(events),
        "scanned_per_remove": [sc1, sc2],
        "raw_int_after_cancel": st.raw_sum(0, now),
        "raw_int_genesis": oracle.raw_sum(0, now),
        "bitwise_exact": st.raw_sum(0, now) == oracle.raw_sum(0, now),
        "weight_exact": st.weight(0, now).hex() == oracle.weight(0, now).hex(),
    }


def eval_ambiguity_stream(i):
    r = rng_legacy_b(f"ambiguity/{i}")
    rows = [
        Record(r.randrange(4), r.random() < 0.36, r.randrange(16), r.randint(1, 10), r.randrange(8))
        for _ in range(512)
    ]
    engines = {m: IndexedDisambiguator(rows) for m in MODES}
    before, _, full = genesis(rows)
    out = dict(
        cluster=i,
        length=len(rows),
        full_checks=full,
        steps=[],
        index_entries=sum(map(len, engines["indexed"].candidates.values())),
    )
    deleted = set()

    def top(s):
        return sorted(s, key=lambda e: (-s[e], e))[:4]

    for _ in range(3):
        counts = Counter(before.values())
        target = min(counts, key=lambda j: (-counts[j], j))
        deleted.add(target)
        gold, totals, _ = genesis(rows, deleted)
        step = dict(
            removed=target,
            changed=counts[target],
            fallback=sum(v == target and k in gold for k, v in before.items()),
        )
        for m, eng in engines.items():
            costs = eng.retract(target, m)
            actual = eng.sums
            err = max(
                (abs(actual.get(e, 0) - totals.get(e, 0)) for e in actual.keys() | totals.keys()), default=0
            )
            ok = dict(bindings=eng.bindings == gold, totals=actual == totals, top4=top(actual) == top(totals))
            step[m] = dict(**costs, **ok, joint=all(ok.values()), error=err / Q_SCALE)
            if m != "filter":
                assert step[m]["joint"] and err == 0
        out["steps"].append(step)
        before = gold
    return out


def summarize_repair(rows):
    def summary(j, m):
        part = [r["steps"][j][m] for r in rows]
        stats = {k + "_ok": sum(x[k] for x in part) for k in ("bindings", "totals", "top4", "joint")}
        for field in ("positions", "checks_live", "checks_including_tombstones"):
            denom = "length" if field == "positions" else "full_checks"
            stats[field + "_fraction"] = np.quantile(
                [x[field] / r[denom] for x, r in zip(part, rows, strict=True)], [0.5, 0.95, 1]
            ).tolist()
        return dict(**stats, max_error=max(x["error"] for x in part))

    steps = [{m: summary(j, m) for m in MODES} for j in range(3)]
    first = [r["steps"][0] for r in rows]
    return dict(
        n_streams=len(rows),
        length=rows[0]["length"],
        window=WINDOW,
        soft_window=128,
        changed_streams=sum(x["changed"] > 0 for x in first),
        fallback_streams=sum(x["fallback"] > 0 for x in first),
        total_changed_bindings=sum(x["changed"] for x in first),
        total_fallbacks=sum(x["fallback"] for x in first),
        median_index_entries=float(np.median([r["index_entries"] for r in rows])),
        steps=steps,
        all_three_joint={m: sum(all(s[m]["joint"] for s in r["steps"]) for r in rows) for m in MODES},
        position_gate=steps[0]["indexed"]["positions_fraction"][0] < 0.1,
    )


def noise_stats(bps):
    stories = [s for b in bps if b["split"] == "test" for s in b["stories"]]
    flags = [[p != s["p_curr"] for _, p, _ in s["recent_reports"]] for s in stories]
    assert all(len(x) == 9 and sum(x) <= 4 for x in flags)
    return dict(
        initial_error_probability=0.32,
        group_size=9,
        min_correct=5,
        resample="whole group",
        stories=len(stories),
        shifted=sum(s["shifted"] for s in stories),
        recent_n=sum(map(len, flags)),
        recent_errors=sum(map(sum, flags)),
        recent_error_rate=float(np.mean(flags)),
        last_errors=sum(x[-1] for x in flags),
        last_error_rate=float(np.mean([x[-1] for x in flags])),
    )


# The two dialogue diagnostics share the same surviving turns, seeds and write-time captures.
class Dialogue:
    def __init__(self, data, c, method, deleted=()):
        self.method = method
        self.times = turn_times(c["nodes"])
        self.end = max(self.times.values()) + 1e-6
        self.nodes = {
            n["id"]: (n["embedding_text"], data.vectors[n["embedding_text"]])
            for n in c["nodes"]
            if n["id"] not in deleted
        }
        self.struct = {(e["src"], e["dst"]): e["weight"] for e in data.graphs[c["id"]]}
        self.state = WindowedAbelianState()
        self.deps = defaultdict(set)
        self.captures = []
        self.seeds = {}
        self.vectors = data.vectors
        if method != "WindowedAbelian":
            return
        index = defaultdict(set)
        sessions = {n["id"]: n["session"] for n in c["nodes"]}
        for n in c["nodes"]:
            sid = n["id"]
            if sid not in self.nodes or not objective(n):
                continue
            names = sorted(anchored_entities(n, data.mentions, c["speakers"]))
            matched = sorted({a for name in names for a in index[name]})
            for a, b in itertools.combinations(matched, 2):
                if (
                    n["session"] in (sessions[a], sessions[b])
                    or (a, b) in self.struct
                    or (b, a) in self.struct
                ):
                    continue
                self.captures.append((sid, a, b))
                self.write(sid, a, b, self.times[sid])
            for name in names:
                index[name].add(sid)

    def write(self, sid, a, b, day):
        key = (sid, a, b)
        self.state.add(key, (a, b), day, 1)
        for src in key:
            self.deps[src].add(key)

    def retract(self, sid, now):
        del self.nodes[sid]
        self.seeds.clear()
        for key in self.deps[sid]:
            if key in self.state.index:
                self.state.remove(key, now)

    def weights(self, now):
        return {e: min(1.0, q / self.state.scale) for e, q in self.state.totals(now).items()}

    def graph(self, now):
        edges = {(a, b): w for (a, b), w in self.struct.items() if a in self.nodes and b in self.nodes}
        for (a, b), w in sorted(self.weights(now).items()):
            for pair in ((a, b), (b, a)):
                edges[pair] = max(w, edges.get(pair, 0))
        return DialogueIndex(self.nodes, edges)

    def read20(self, idx, text):
        if text not in self.seeds:
            self.seeds[text] = idx.seeds(text, self.vectors[text], False)
        seed, base = self.seeds[text]
        scores = dict(zip(idx.ids, idx.score(seed, 0.65)[1]))
        return sorted(base, key=lambda i: -round(scores[i], 14))[:20]

    def inject(self, noise):
        # Read-only methods have no state transition on noise queries.
        for step in range(80):
            now = self.end + (step + 1) * 0.0001
            ids = self.read20(self.graph(now), noise[step % len(noise)]["text"])
            if self.method == "UngatedHebb":
                for a, b in itertools.combinations(sorted(ids), 2):
                    self.write(step, a, b, now)


def dialogue_stress(data, c, queries, labels):
    methods = ("StaticGraph", "WindowedAbelian", "UngatedHebb")
    mem = {m: Dialogue(data, c, m) for m in methods}
    ref = mem["WindowedAbelian"]
    noise = choose_noise(c["id"], data.conversations)
    support = {(a, b) for _, a, b in ref.captures}
    result = dict(
        cluster=c["id"],
        natural_events=len(ref.captures),
        active_edges=len(ref.weights(ref.end)),
        noise=[x["source"] for x in noise],
        methods={m: [] for m in methods},
    )

    def observe(engine, phase, now, oracle=None):
        graph = engine.graph(now)
        weights = engine.weights(now)
        assoc = {e for e in weights if e not in engine.struct and e[::-1] not in engine.struct}
        natural = {(a, b) for s, a, b in ref.captures if all(i in engine.nodes for i in (s, a, b))}
        ids = {q["id"]: engine.read20(graph, q["query"]) for q in queries}
        assert all(len(x) == 20 and set(x) <= engine.nodes.keys() for x in ids.values())
        row = dict(
            phase=phase,
            selected=ids,
            hits=sum(set(labels[k]["evidence"]) <= set(v) for k, v in ids.items()),
            nonstructural=len(assoc),
            parasitic=len(assoc - natural),
        )
        if oracle:
            other = oracle.weights(now)
            check = oracle.graph(now)
            row["max_error"] = max(
                (abs(weights.get(e, 0) - other.get(e, 0)) for e in weights.keys() | other.keys()), default=0.0
            )
            row["mismatches"] = sum(ids[q["id"]] != oracle.read20(check, q["query"]) for q in queries)
            if engine.method != "UngatedHebb":
                assert not row["max_error"] and not row["mismatches"]
        result["methods"][engine.method].append(row)

    for engine in mem.values():
        observe(engine, "pre", ref.end)
        engine.inject(noise)
        observe(engine, "post", ref.end + 0.008)
    counts = Counter(s for s, _, _ in ref.captures)
    endpoints = Counter(
        x for pair in support | set(mem["UngatedHebb"].weights(ref.end + 0.008)) for x in pair
    )
    plan = sorted(counts, key=lambda s: (-counts[s], s))
    plan += [s for s in sorted(endpoints, key=lambda s: (-endpoints[s], s)) if s not in counts]
    result["deleted"] = plan[:3]
    assert len(plan) >= 3
    for j, sid in enumerate(plan[:3], 1):
        now = ref.end + (80 + j) * 0.0001
        for m, engine in mem.items():
            engine.retract(sid, now)
            oracle = Dialogue(data, c, m, plan[:j])
            if m == "UngatedHebb":
                oracle.inject(noise)
            observe(engine, f"delete{j}", now, oracle)
    return result


def run_locomo_diagnostic():
    data, labels = load_cache(LOCO)
    rows, stress = [], []
    for c in data.conversations:
        if c["split"] != "test":
            continue
        queries = [q for q in data.queries if q["conversation"] == c["id"]]
        memory = Dialogue(data, c, "WindowedAbelian")
        idx = memory.graph(memory.end)
        for q in queries:
            label = labels[q["id"]]
            probe = Probe(
                q["id"], q["query"], data.vectors[q["query"]], tuple((x,) for x in label["evidence"])
            )
            rec = evaluate(
                idx, probe, 0.65, False, *idx.seeds(probe.text, probe.vector, False), c["id"], len(probe.gold)
            )
            rows.append(dict(**rec, category=label["category"]))
        stress.append(dialogue_stress(data, c, queries, labels))

    def aggregate(part):
        return dict(n=len(part), hits={k: sum(r["hits"][k] for r in part) for k in CELLS})

    k4 = {k: aggregate([r for r in rows if r["category"] == k]) for k in ("single", "multi", "temporal")}
    k4["all"] = aggregate(rows)
    k20 = {}
    for m in stress[0]["methods"]:
        phases = {}
        for group in zip(*(s["methods"][m] for s in stress), strict=True):
            n = sum(r["nonstructural"] for r in group)
            p = sum(r["parasitic"] for r in group)
            phases[group[0]["phase"]] = dict(
                hits=sum(r["hits"] for r in group),
                parasitic=p,
                nonstructural=n,
                parasitic_rate=p / n if n else None,
                max_error=max(r.get("max_error", 0) for r in group),
                mismatches=sum(r.get("mismatches", 0) for r in group),
            )
        k20[m] = dict(
            phases=phases,
            max_error=max(x["max_error"] for x in phases.values()),
            mismatches=sum(x["mismatches"] for x in phases.values()),
            comparisons=3 * len(rows),
        )
    return dict(
        k4=k4,
        k20=k20,
        clusters=len(stress),
        min_holm=7 * 2 / 2 ** len(stress),
        natural_capture=sum(bool(x["natural_events"]) for x in stress),
        active_capture=sum(bool(x["active_edges"]) for x in stress),
    ), dict(k4=rows, k20=stress)


def build_registration(cache_dir: Path) -> dict:
    tracked = (
        [ROOT / p for p in CODE_FILES]
        + [
            cache_dir / "texts.json",
            cache_dir / "vectors.npz",
            cache_dir / "embed_meta.json",
        ]
        + [LOCO / p for p in CACHE_FILES]
    )
    return {
        "seed_closed": SEED_CLOSED,
        "seed_legacy_b": SEED_LEGACY_B,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "k_budget": K_BUDGET,
        "alphas": ALPHAS,
        "retrieval_methods": RETRIEVAL_METHODS,
        "probe_kinds": PROBE_KINDS,
        "state_methods": STATE_METHODS,
        "scales": SCALES,
        "inputs": {f.resolve().relative_to(ROOT).as_posix(): sha256_file(f) for f in tracked},
    }


def check_registration(cache_dir: Path) -> dict:
    reg = build_registration(cache_dir)
    if not LOCK_PATH.is_file() or (dump_json(reg) + "\n").encode("utf-8") != LOCK_PATH.read_bytes():
        raise ValueError("Lock mismatch: protocol, code, or frozen inputs changed")
    return reg


def summarize_retrieval(rows: list[dict], alpha_choices: dict[str, float]) -> dict:
    fixed = [r for r in rows if r["alpha"] == 0.65]
    clusters = sorted({r["cluster"] for r in fixed})

    def aggregate_subset(subset: list[dict]) -> dict:
        return {
            "n": len(subset),
            "entry_top1": sum(r["entry_rrf_rank"] == 1 for r in subset),
            "entry_top3": sum(0 < r["entry_rrf_rank"] <= 3 for r in subset),
            "hits": {m: sum(r["hits"][m] for r in subset) for m in RETRIEVAL_METHODS},
            "rates": {m: float(sum(r["hits"][m] for r in subset) / len(subset)) for m in RETRIEVAL_METHODS},
            "outside": {m: float(np.mean([r["outside"][m] for r in subset])) for m in RETRIEVAL_METHODS},
        }

    by_kind = {kind: aggregate_subset([r for r in fixed if r["kind"] == kind]) for kind in PROBE_KINDS}
    overall = aggregate_subset(fixed)
    tuned = {m: sum(r["hits"][m] for r in rows if r["alpha"] == alpha_choices[m]) for m in RETRIEVAL_METHODS}

    # Build 24-cluster paired contrast vectors for Holm-corrected inference
    def cluster_means(filter_fn, contrast_fn) -> list[float]:
        out = []
        for c in clusters:
            sub = [r for r in fixed if r["cluster"] == c and filter_fn(r)]
            out.append(float(np.mean([contrast_fn(r["hits"]) for r in sub])))
        return out

    contrasts = {
        "overall_GC-NC": cluster_means(lambda _r: True, lambda h: h["GC"] - h["NC"]),
        "overall_GC-GF": cluster_means(lambda _r: True, lambda h: h["GC"] - h["GF"]),
        "overall_GC-NF": cluster_means(lambda _r: True, lambda h: h["GC"] - h["NF"]),
        "1hop_curr_GC-NC": cluster_means(lambda r: r["kind"] == "1hop_current", lambda h: h["GC"] - h["NC"]),
        "2hop_curr_GC-NC": cluster_means(lambda r: r["kind"] == "2hop_current", lambda h: h["GC"] - h["NC"]),
        "1hop_orig_GC-NoTime": cluster_means(
            lambda r: r["kind"] == "1hop_original", lambda h: h["GC"] - h["GC_NoTime"]
        ),
        "current_all_216": cluster_means(
            lambda r: r["temporal"] == "current", lambda h: h["GC"] - h["GC_Latest1"]
        ),
        "current_non_retracted_144": cluster_means(
            lambda r: r["kind"] in PROBE_KINDS[:2], lambda h: h["GC"] - h["GC_Latest1"]
        ),
        "2hop_ret_GC-FilterOnly": cluster_means(
            lambda r: r["kind"] == "2hop_retracted", lambda h: h["GC"] - h["GC_FilterOnly"]
        ),
    }
    effects = paired_inference(contrasts, seed=SEED_CLOSED)

    for name, kinds in (
        ("current_all_216", (*PROBE_KINDS[:2], PROBE_KINDS[-1])),
        ("current_non_retracted_144", PROBE_KINDS[:2]),
    ):
        part = aggregate_subset([r for r in fixed if r["kind"] in kinds])
        effects[name].update(n=part["n"], hits=part["hits"])
    gates = {
        "multi_hop_routing_2hop": (
            effects["2hop_curr_GC-NC"]["delta"] >= 0.15
            and effects["2hop_curr_GC-NC"]["ci"][0] > 0
            and effects["2hop_curr_GC-NC"]["holm"] < 0.01
        ),
        "multi_hop_routing_overall": (
            effects["overall_GC-NC"]["delta"] >= 0.15
            and effects["overall_GC-NC"]["ci"][0] > 0
            and effects["overall_GC-NC"]["holm"] < 0.01
        ),
        "chain_assembly_overall": (
            effects["overall_GC-GF"]["delta"] >= 0.15
            and effects["overall_GC-GF"]["ci"][0] > 0
            and effects["overall_GC-GF"]["holm"] < 0.01
        ),
        "temporal_version_selection": (
            effects["1hop_orig_GC-NoTime"]["delta"] >= 0.20
            and effects["1hop_orig_GC-NoTime"]["ci"][0] > 0
            and effects["1hop_orig_GC-NoTime"]["holm"] < 0.01
        ),
        "window_noise_aggregation": (
            effects["current_all_216"]["delta"] >= 0.10
            and effects["current_all_216"]["ci"][0] > 0
            and effects["current_all_216"]["holm"] < 0.01
        ),
        "end_to_end_rediscovery": (
            effects["2hop_ret_GC-FilterOnly"]["delta"] >= 0.30
            and effects["2hop_ret_GC-FilterOnly"]["ci"][0] > 0
            and effects["2hop_ret_GC-FilterOnly"]["holm"] < 0.01
        ),
    }

    return {
        "n_clusters": len(clusters),
        "fixed": overall,
        "tuned": tuned,
        "by_probe": by_kind,
        "effects": effects,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def summarize_module_b(
    state_rows: list[dict],
    state_choices: dict[str, int],
    ops: list[dict],
    horizon: dict,
    redisc: list[dict],
) -> dict:
    by_method = {}
    rec_vectors: dict[str, list[int]] = {}
    for m in STATE_METHODS:
        sub = sorted(
            [r for r in state_rows if r["method"] == m and r["tau"] == 30],
            key=lambda x: int(x["cluster"]),
        )
        rec_vectors[m] = [r["recovery"] for r in sub]
        by_method[m] = {
            "n": len(sub),
            "pre": sum(r["pre"] for r in sub),
            "recovery": sum(r["recovery"] for r in sub),
            "tuned": sum(
                r["recovery"] for r in state_rows if r["method"] == m and r["tau"] == state_choices[m]
            ),
            "mask_trials": len(sub) * 4,
            "mask_ok": sum(r["mask_ok"] for r in sub),
            "stale": sum(r["stale"] for r in sub),
            "restored": sum(int(r["restored"]) for r in sub),
        }

    pair_contrasts = {
        "WindowedAbelian-LayeredAbelian": [
            a - b
            for a, b in zip(
                rec_vectors["WindowedAbelianState"], rec_vectors["LayeredAbelianState"], strict=True
            )
        ],
        "WindowedAbelian-HebbianDualTrack": [
            a - b
            for a, b in zip(rec_vectors["WindowedAbelianState"], rec_vectors["HebbianDualTrack"], strict=True)
        ],
        "WindowedAbelian-DiscreteWindow": [
            a - b
            for a, b in zip(rec_vectors["WindowedAbelianState"], rec_vectors["DiscreteWindow"], strict=True)
        ],
        "LayeredAbelian-DiscreteWindow": [
            a - b
            for a, b in zip(rec_vectors["LayeredAbelianState"], rec_vectors["DiscreteWindow"], strict=True)
        ],
    }
    state_effects = paired_inference(pair_contrasts, seed=SEED_LEGACY_B)

    cost_rows = []
    for n in (100, 300, 1000):
        for m in STATE_METHODS:
            part = [r for r in ops if r["n"] == n and r["method"] == m]
            cost_rows.append(
                {
                    "n": n,
                    "method": m,
                    "checks": sorted({r["scanned"] for r in part}),
                    "exact": sum(int(r["exact"]) for r in part),
                    "count": len(part),
                    "within_1e_12": sum(int(r["within"]) for r in part),
                    "max_error": max(r["error"] for r in part),
                    "max_weight_error": max(r["weight_error"] for r in part),
                }
            )

    precision = {}
    for m in STATE_METHODS:
        part = [r for r in cost_rows if r["method"] == m]
        precision[m] = {key: sum(r[key] for r in part) for key in ("count", "exact", "within_1e_12")}
        precision[m]["max_weight_error"] = max(r["max_weight_error"] for r in part)
    return dict(
        state=by_method,
        effects=state_effects,
        cost=cost_rows,
        precision=precision,
        tau=30,
        long_horizon_25000d=horizon,
        rediscovery=summarize_repair(redisc),
    )


def cmd_run(cache_dir: Path, out_dir: Path) -> None:
    reg = check_registration(cache_dir)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    write_exclusive(out_dir / "protocol.json", reg)

    vec_bank, embed_meta = load_vector_cache(cache_dir)
    bps = all_blueprints()

    # 1. Run Dev Split First & Freeze Selection Before Scoring Test Split
    dev_ret_rows = []
    for bp in [b for b in bps if b["split"] == "dev"]:
        g_rep, g_flt, probes = instantiate_cluster(bp, vec_bank)
        for pr in probes:
            q_vec = vec_bank[digest_str(pr.text)]
            for a in ALPHAS:
                dev_ret_rows.append(evaluate_probe(g_rep, g_flt, pr, q_vec, a))

    dev_state_rows = [
        eval_conflict_4way("dev", i, m, tau) for i in range(80) for m in STATE_METHODS for tau in SCALES
    ]

    ret_dev_grid = {
        m: [sum(r["hits"][m] for r in dev_ret_rows if r["alpha"] == a) for a in ALPHAS]
        for m in RETRIEVAL_METHODS
    }
    ret_choices = {m: ALPHAS[int(np.argmax(vals))] for m, vals in ret_dev_grid.items()}

    state_dev_grid = {
        m: [sum(r["recovery"] for r in dev_state_rows if r["method"] == m and r["tau"] == t) for t in SCALES]
        for m in STATE_METHODS
    }
    state_choices = {m: SCALES[int(np.argmax(vals))] for m, vals in state_dev_grid.items()}

    selection_obj = {
        "choices": {"retrieval": ret_choices, "state": state_choices},
        "dev_hits": {"retrieval": ret_dev_grid, "state": state_dev_grid},
    }
    write_exclusive(out_dir / "dev.json", {"retrieval": dev_ret_rows, "state": dev_state_rows})
    write_exclusive(out_dir / "selection.json", selection_obj)

    # 2. Run Test Split (Module A + LoCoMo diagnostic + Module B)
    test_ret_rows, audit = [], []
    for bp in [b for b in bps if b["split"] == "test"]:
        g_rep, g_flt, probes = instantiate_cluster(bp, vec_bank)
        for pr in probes:
            q_vec = vec_bank[digest_str(pr.text)]
            for a in ALPHAS:
                test_ret_rows.append(evaluate_probe(g_rep, g_flt, pr, q_vec, a))

        audit.extend(g_rep.audit)
    write_exclusive(out_dir / "bindings.json", audit)
    locomo_diag, dialogues = run_locomo_diagnostic()
    write_exclusive(out_dir / "locomo.json", dialogues)

    test_state_rows = [
        eval_conflict_4way("test", i, m, tau) for i in range(240) for m in STATE_METHODS for tau in SCALES
    ]

    ops, timings = [], defaultdict(list)
    for n in (100, 300, 1000):
        for rep in range(102):
            for row, ns in eval_single_item_cost_4way(n, rep):
                if rep > 0:  # discard warmup rep 0
                    ops.append(row)
                    timings[f"{n}/{row['method']}"].append(ns)

    timing_obj = {
        "excluded_from_deterministic_manifest": True,
        "unit": "microseconds",
        "stats": {
            k: {
                "count": len(v),
                "p50": round(float(np.quantile(v, 0.50)) / 1000.0, 3),
                "p95": round(float(np.quantile(v, 0.95)) / 1000.0, 3),
            }
            for k, v in sorted(timings.items())
        },
    }

    horizon_res = eval_long_horizon_stress()
    redisc_rows = [eval_ambiguity_stream(i) for i in range(120)]

    summary_obj = {
        "embedding_meta": dict(embed_meta, new_api_calls=0),
        "noise": noise_stats(bps),
        "alpha": 0.65,
        "k": K_BUDGET,
        "repair_checks": len(audit),
        "module_a": summarize_retrieval(test_ret_rows, ret_choices),
        "locomo_diagnostic": locomo_diag,
        "module_b": summarize_module_b(test_state_rows, state_choices, ops, horizon_res, redisc_rows),
    }

    write_exclusive(out_dir / "test-retrieval.json", [r for r in test_ret_rows if r["alpha"] == 0.65])
    write_exclusive(out_dir / "sensitivity.json", [r for r in test_ret_rows if r["alpha"] != 0.65])
    write_exclusive(out_dir / "test-state.json", test_state_rows)
    write_exclusive(out_dir / "operations.json", ops)
    write_exclusive(out_dir / "rediscovery.json", redisc_rows)
    write_exclusive(out_dir / "summary.json", summary_obj)
    write_exclusive(out_dir / "timing.json", timing_obj)

    det_files = {
        p.name: sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.name not in {"timing.json", "manifest.json"}
    }
    write_exclusive(
        out_dir / "manifest.json",
        {"lock_sha256": sha256_file(LOCK_PATH), "files": det_files},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("lock", "run"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    # Strictly enforce offline & zero-credential guard for `lock` and `run`
    sys.addaudithook(guard)
    if args.action == "lock":
        load_vector_cache(args.cache)
        write_exclusive(LOCK_PATH, build_registration(args.cache))
        print(f"Locked {LOCK_PATH} ({sha256_file(LOCK_PATH)})")
    elif args.action == "run":
        cmd_run(args.cache, args.output)
        print(f"Completed {args.output} ({sha256_file(args.output / 'manifest.json')})")


if __name__ == "__main__":
    main()

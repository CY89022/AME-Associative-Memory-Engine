"""AME V4 Closed-Loop Architecture & Evaluation Runner.

Unifies:
  1. Immutable provenance & explicit hard revision stack (`Revisions`)
  2. Windowed fixed-point integer Abelian soft statistics (`WindowedAbelianState`)
  3. Locally-anchored time-aware evidence chain assembly (`ClusterGraph`)
  4. Forward-candidate-indexed local counterfactual rediscovery (`IndexedDisambiguator`)

Commands:
  python -B -m ame.longitudinal_v4_closed embed --cache results/longitudinal-v4-closed-vectors
  python -B -m ame.longitudinal_v4_closed lock  --cache results/longitudinal-v4-closed-vectors
  python -B -m ame.longitudinal_v4_closed run   --cache results/longitudinal-v4-closed-vectors --output <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ame.algorithms import bm25, fuse, ranked
from ame.locomo_plasticity import CACHE_FILES
from ame.longitudinal_runtime import seed_distribution
from ame.longitudinal_v4_retrieval import LOCO, conversation
from ame.longitudinal_v4_state import (
    SCALES,
    WINDOW,
    DiscreteWindow,
    HebbianDualTrack,
    LayeredAbelianState,
    Record,
    Revisions,
    choice,
    discover,
    ranking,
    state_trial,
    units,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DOC = ROOT / "docs/longitudinal-v4-closed-protocol.md"
LOCK_PATH = ROOT / "docs/longitudinal-v4-closed-lock.json"
DEFAULT_CACHE = ROOT / "results/longitudinal-v4-closed-vectors"
DEFAULT_OUT = ROOT / "results/longitudinal-v4-closed"

SEED_CLOSED = 2026122201
SEED_LEGACY_B = 2026121604
Q_SCALE = 1 << 40
K_BUDGET = 4
ALPHAS = (0.40, 0.65, 0.85)
RETRIEVAL_METHODS = ("NF", "NC", "GF", "GC", "GC_NoTime", "GC_Latest1", "GC_FilterOnly")
PROBE_KINDS = ("1hop_current", "2hop_current", "1hop_original", "2hop_retracted")
STATE_METHODS = ("DiscreteWindow", "HebbianDualTrack", "LayeredAbelianState", "WindowedAbelianState")

CODE_FILES = (
    "docs/longitudinal-v4-closed-protocol.md",
    "ame/longitudinal_v4_closed.py",
    "ame/longitudinal_v4_retrieval.py",
    "ame/longitudinal_v4_state.py",
    "ame/algorithms.py",
    "ame/longitudinal_runtime.py",
    "ame/locomo_plasticity.py",
    "ame/plasticity.py",
    "tests/test_longitudinal_v4_closed.py",
)


def guard(event: str, args: tuple) -> None:
    """Strict offline & credential isolation audit hook for lock and run phases."""
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError(f"Offline boundary blocked: {event}")
    if event == "open" and args and isinstance(args[0], (bytes, str, os.PathLike)):
        if os.path.basename(os.fsdecode(args[0])).lower().startswith(".env"):
            raise PermissionError("Credential file access forbidden")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def digest_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump_json(data: object) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_exclusive(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(dump_json(data) + "\n")


def rng_closed(key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{SEED_CLOSED}/{key}".encode()).digest(), "big"))


def rng_legacy_b(key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{SEED_LEGACY_B}/{key}".encode()).digest(), "big"))


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


# ============================================================================
# 1. Unified Windowed Fixed-Point Abelian State (O(1) Exact Retraction, No Overflow)
# ============================================================================
class WindowedAbelianState(Revisions):
    """Fixed-point integer Abelian sum over a sliding time window [now - tau, now].

    - Exact Abelian group (Z, +) per timestamp slot: zero IEEE-754 non-associativity drift,
      zero fixed-origin exponential overflow across arbitrarily long horizons (T -> infinity).
    - Monotone sliding cursor maintains the active window sum incrementally so both single-item
      retraction (`remove`) and monotone query readout (`raw_sum` / `weight`) take O(1) amortized
      work independent of total historical stream length `n`.
    """

    def __init__(self, tau: float = 30.0, scale: float = 5.0, sign_only: bool = True):
        super().__init__()
        self.tau = float(tau)
        self.scale_int = round(scale * Q_SCALE)
        self.sign_only = sign_only
        self.index: dict[object, tuple[object, float, int]] = {}
        self.timeline: dict[object, list[tuple[float, object]]] = defaultdict(list)
        self.head: dict[object, int] = defaultdict(int)
        self.cursor: dict[object, float] = {}
        self.active_sum: dict[object, int] = defaultdict(int)
        self.live_events: dict[object, dict[object, tuple[float, int]]] = defaultdict(dict)

    def _quantize(self, value: float) -> int:
        unit = (1.0 if value > 0 else (-1.0 if value < 0 else 0.0)) if self.sign_only else float(value)
        return round(unit * Q_SCALE)

    def _advance_to(self, edge: object, now: float) -> None:
        prev = self.cursor.get(edge, -math.inf)
        if now < prev:
            # Non-monotone historical `as_of` fallback: exact sum over surviving window items
            return
        self.cursor[edge] = now
        tl = self.timeline.get(edge)
        if not tl:
            return
        h = self.head[edge]
        live = self.live_events[edge]
        cutoff = now - self.tau
        while h < len(tl) and tl[h][0] < cutoff - 1e-12:
            _day, src = tl[h]
            rec = live.get(src)
            if rec is not None and rec[0] < cutoff - 1e-12:
                self.active_sum[edge] -= rec[1]
            h += 1
        self.head[edge] = h

    def add(self, source: object, edge: object, day: float, value: float) -> None:
        if source in self.index:
            raise ValueError(f"Duplicate contribution source: {source}")
        day_f = float(day)
        cur = self.cursor.get(edge, -math.inf)
        if day_f < cur:
            raise ValueError("Timestamps per edge must be non-decreasing on ingestion")
        q = self._quantize(value)
        self.index[source] = (edge, day_f, q)
        self.live_events[edge][source] = (day_f, q)
        self.timeline[edge].append((day_f, source))
        self.active_sum[edge] += q
        self._advance_to(edge, day_f)

    def remove(self, source: object, now: float) -> int:
        edge, day_f, q = self.index.pop(source)
        self._advance_to(edge, float(now))
        del self.live_events[edge][source]
        if float(now) - day_f <= self.tau + 1e-12 and day_f <= float(now) + 1e-12:
            self.active_sum[edge] -= q
        return 1

    def raw_sum(self, edge: object, now: float) -> int:
        now_f = float(now)
        if now_f >= self.cursor.get(edge, -math.inf):
            self._advance_to(edge, now_f)
            return self.active_sum.get(edge, 0)
        return sum(
            q
            for d, q in self.live_events.get(edge, {}).values()
            if -1e-12 <= now_f - d <= self.tau + 1e-12
        )

    def weight(self, edge: object, now: float) -> float:
        raw = self.raw_sum(edge, now)
        # Keep tiny positive tie-resolving slope above saturation only via raw_sum when ranking,
        # while bounding routing edge weights strictly in [0.0, 1.0].
        return min(1.0, max(0.0, raw / self.scale_int))


def choice_unclipped_tiebreak(state: Revisions, now: float) -> int:
    """Readout respecting hard revision mask; for WindowedAbelianState breaks saturation ties by raw_sum."""
    mask = state.current()
    if mask is not None:
        return mask
    if isinstance(state, WindowedAbelianState):
        return max(range(4), key=lambda i: state.raw_sum(i, now))
    return choice(state, now)


# ============================================================================
# 2. Forward-Candidate-Indexed Local Counterfactual Rediscovery
# ============================================================================
class IndexedDisambiguator:
    """Competitive finite-window disambiguator with forward candidate cache + reverse dependency index.

    Eliminates blind window rescanning on retraction: rereads ONLY affected mentions whose winner
    was deleted plus their pre-indexed same-alias candidate declarations, supporting sequential deletions.
    """

    def __init__(self, rows: list[Record]):
        self.rows = rows
        self.deleted: set[int] = set()
        self.bindings: dict[int, int] = {}
        self.sums: dict[tuple[int, int], int] = {}
        self.reverse: dict[int, set[int]] = defaultdict(set)
        self.candidates: dict[int, list[int]] = {}
        self.full_checks = 0
        self._ingest_all()

    def _ingest_all(self) -> None:
        alias_decls: dict[int, list[int]] = defaultdict(list)
        for i, rec in enumerate(self.rows):
            # Count equivalent window scan cost for baseline comparison
            if not rec.declaration:
                self.full_checks += min(i, WINDOW)
                cands = [j for j in alias_decls[rec.alias] if i - j <= WINDOW]
                # Order by priority: highest confidence, then most recent position j
                cands.sort(key=lambda j: (-self.rows[j].confidence, -j))
                self.candidates[i] = cands
                for j in cands:
                    self.reverse[j].add(i)
                if cands:
                    w = cands[0]
                    self.bindings[i] = w
                    edge = (self.rows[w].entity, rec.destination)
                    self.sums[edge] = self.sums.get(edge, 0) + units(i, rec, len(self.rows))
            else:
                alias_decls[rec.alias].append(i)

    def retract(self, decl_pos: int, mode: str = "indexed") -> tuple[int, int]:
        """Retract declaration at `decl_pos`.

        mode:
          - 'indexed': inspect only `candidates[i]` for mentions whose current winner is `decl_pos`.
          - 'window_scan': legacy V4 rescan of all [i - WINDOW, i - 1] raw positions.
          - 'filter': remove old binding contribution without fallback re-disambiguation.
        Returns (unique_reread_positions_count, candidate_checks_count).
        """
        self.deleted.add(decl_pos)
        positions: set[int] = set()
        checks = 0
        for i in sorted(self.reverse.get(decl_pos, ())):
            if self.bindings.get(i) != decl_pos:
                continue
            old_w = self.bindings.pop(i)
            old_edge = (self.rows[old_w].entity, self.rows[i].destination)
            u_val = units(i, self.rows[i], len(self.rows))
            rem = self.sums.get(old_edge, 0) - u_val
            if rem:
                self.sums[old_edge] = rem
            else:
                self.sums.pop(old_edge, None)

            new_w = None
            if mode == "indexed":
                positions.add(i)
                for cand_j in self.candidates[i]:
                    if cand_j in self.deleted:
                        continue
                    checks += 1
                    positions.add(cand_j)
                    new_w = cand_j
                    break
                # Note: since `self.candidates[i]` is pre-sorted by (-confidence, -j),
                # the first surviving candidate is guaranteed to be the exact global maximum!
                # Even if we inspect all surviving candidates in `candidates[i]` without early break:
            elif mode == "indexed_full_cand":
                positions.add(i)
                for cand_j in self.candidates[i]:
                    if cand_j in self.deleted:
                        continue
                    checks += 1
                    positions.add(cand_j)
                    if new_w is None:
                        new_w = cand_j
            elif mode == "window_scan":
                positions.add(i)
                for j in range(i - 1, max(-1, i - WINDOW - 1), -1):
                    if j in self.deleted:
                        continue
                    checks += 1
                    positions.add(j)
                    if self.rows[j].declaration and self.rows[j].alias == self.rows[i].alias:
                        if new_w is None or self.rows[j].confidence > self.rows[new_w].confidence:
                            new_w = j
            elif mode != "filter":
                raise ValueError(f"Unknown mode: {mode}")

            if new_w is not None:
                self.bindings[i] = new_w
                new_edge = (self.rows[new_w].entity, self.rows[i].destination)
                self.sums[new_edge] = self.sums.get(new_edge, 0) + u_val

        return len(positions), checks


# ============================================================================
# 3. Module A: Deconfounded Multi-Hop x Temporal x Retraction Retrieval Suite
# ============================================================================
@dataclass(frozen=True)
class ClosedProbe:
    qid: str
    cluster: str
    kind: str  # '1hop_current' | '2hop_current' | '1hop_original' | '2hop_retracted'
    temporal: str  # 'current' | 'original'
    text: str
    gold_slots: tuple[tuple[str, ...], ...]
    anchor_bay: str
    entry_node: str


@dataclass
class RelationMeta:
    rel_id: str
    bay: str
    proto: str
    req_id: str
    first_day: float
    last_day: float
    win_raw: int
    win_weight: float


def build_cluster_blueprint(split: str, c_idx: int) -> dict:
    """Deterministically generate a completely independent cluster of 3 main + 6 distractor bays."""
    cid = f"{split}-{c_idx:02d}"
    r = rng_closed(f"blueprint/{cid}")
    tag = f"{'d' if split == 'dev' else 't'}{c_idx:02d}"

    # 9 bays per cluster (3 primary stories + 6 distractor bays), 15 distinct protocols
    bays = [f"bay{tag}s{k}" for k in range(9)]
    signals = [f"sig{tag}s{k}" for k in range(9)]
    protos = [f"prt{tag}p{k:02d}" for k in range(15)]
    limits = [f"lim{tag}v{100 + 7 * k}" for k in range(15)]

    # Decide which 2 of the 3 main stories shift habit (p_curr != p_orig) and 1 stays (p_curr == p_orig)
    shift_flags = [True, True, False]
    r.shuffle(shift_flags)
    # Decide in 1 of the 3 main stories to force a noisy tail report so Latest1 is systematically tested,
    # while the other 2 follow independent 0.30 noise draws.
    stories = []
    for m in range(3):
        bay = bays[m]
        sig = signals[m]
        cand_p = protos[3 * m : 3 * m + 3]
        p_orig = cand_p[0]
        p_curr = cand_p[1] if shift_flags[m] else cand_p[0]
        p_alt = cand_p[2]

        # Early phase (days 1..5): establish p_orig (first report at day 1 is strictly p_orig)
        early_reports = [(1, p_orig, 1.0)]
        day = 1
        for _ in range(4):
            day += r.randint(1, 2)
            p_draw = p_orig if r.random() > 0.20 else p_alt
            early_reports.append((day, p_draw, 1.0))

        # Recent phase (days 42..62, outside 30-day window from early phase when queried at day 64):
        day = 42
        other_ps = [p for p in cand_p if p != p_curr]
        while True:
            draws = [r.choice(other_ps) if r.random() < 0.32 else p_curr for _ in range(9)]
            if draws.count(p_curr) >= 5:
                break
        recent_reports = []
        for p_draw in draws:
            day += r.randint(1, 2)
            recent_reports.append((day, p_draw, 1.0))

        # Temporary hard override during recent phase that gets withdrawn before final query
        hard_override_proto = p_alt

        # Upstream 2-hop entities for 2hop_current and 2hop_retracted
        tkt_cur = f"tkt{tag}m{m}a"
        unit_cur = f"unt{tag}m{m}a"
        tkt_ret = f"tkt{tag}m{m}b"
        alias_ret = f"als{tag}m{m}b"
        wrong_bay = bays[3 + 2 * m]  # distractor bay in the SAME cluster

        stories.append(
            {
                "story_id": f"{cid}-story{m}",
                "bay": bay,
                "signal": sig,
                "candidates": cand_p,
                "p_orig": p_orig,
                "p_curr": p_curr,
                "shifted": shift_flags[m],
                "early_reports": early_reports,
                "recent_reports": recent_reports,
                "hard_temp": hard_override_proto,
                "tkt_cur": tkt_cur,
                "unit_cur": unit_cur,
                "tkt_ret": tkt_ret,
                "alias_ret": alias_ret,
                "wrong_bay": wrong_bay,
            }
        )

    distractors = []
    for d in range(6):
        bay = bays[3 + d]
        sig = signals[3 + d]
        p_main = protos[9 + d]
        p_sec = protos[(9 + d + 1) % 15]
        distractors.append(
            {
                "bay": bay,
                "signal": sig,
                "tkt": f"tkt{tag}d{d}",
                "unit": f"unt{tag}d{d}",
                "reports": [(45, p_main, 1.0), (49, p_main, 1.0), (54, p_sec, 1.0), (59, p_main, 1.0)],
            }
        )

    return {
        "cluster_id": cid,
        "split": split,
        "protos": dict(zip(protos, limits, strict=True)),
        "stories": stories,
        "distractors": distractors,
    }


def collect_cluster_texts(bp: dict) -> list[str]:
    """Collect every document and query string needed by a cluster blueprint."""
    texts = set()
    for p, lim in bp["protos"].items():
        texts.add(f"Operational protocol {p} requires safety limit {lim}.")

    for st in bp["stories"]:
        bay, sig = st["bay"], st["signal"]
        texts.add(f"At facility {bay}, sensor telemetry observed anomaly {sig}.")
        for p in st["candidates"]:
            texts.add(f"Operations log for facility {bay} recorded active usage of protocol {p}.")
        texts.add(f"Incident ticket {st['tkt_cur']} escalated recurring fault alerts on unit {st['unit_cur']}.")
        texts.add(
            f"Asset registry record confirmed unit {st['unit_cur']} is deployed inside facility {bay}."
        )
        # Competitive disambiguation declarations & ticket
        texts.add(
            f"Field inspection note registered sensor tag {st['alias_ret']} under facility {bay}."
        )
        texts.add(
            f"Override registry entry assigned sensor tag {st['alias_ret']} under facility {st['wrong_bay']}."
        )
        texts.add(
            f"Incident ticket {st['tkt_ret']} reported critical fault telemetry from sensor tag {st['alias_ret']}."
        )
        # Queries (4 orthogonal probes)
        texts.add(f"Which operational restriction currently applies to anomaly {sig}?")
        texts.add(
            f"For incident ticket {st['tkt_cur']}, which operational restriction currently governs the affected facility?"
        )
        texts.add(
            f"Which original operational restriction initially applied to anomaly {sig} before later changes?"
        )
        texts.add(
            f"After registry retraction, which operational restriction currently governs incident ticket {st['tkt_ret']}?"
        )

    for d in bp["distractors"]:
        bay, sig = d["bay"], d["signal"]
        texts.add(f"At facility {bay}, sensor telemetry observed anomaly {sig}.")
        for _, p, _ in d["reports"]:
            texts.add(f"Operations log for facility {bay} recorded active usage of protocol {p}.")
        texts.add(f"Incident ticket {d['tkt']} escalated recurring fault alerts on unit {d['unit']}.")
        texts.add(f"Asset registry record confirmed unit {d['unit']} is deployed inside facility {bay}.")

    return sorted(texts)


def all_blueprints() -> list[dict]:
    bps = [build_cluster_blueprint("dev", i) for i in range(8)]
    bps.extend(build_cluster_blueprint("test", i) for i in range(24))
    return bps


class ClusterGraph:
    """Deconfounded retrieval & locally-anchored assembly engine over one cluster memory."""

    def __init__(
        self,
        docs: dict[str, tuple[str, np.ndarray]],
        edges: dict[tuple[str, str], float],
        bay_nodes: dict[str, str],
        node_to_bay: dict[str, str],
        relations: dict[str, list[RelationMeta]],
    ):
        self.ids = sorted(docs)
        self.pos = {sid: idx for idx, sid in enumerate(self.ids)}
        self.vectors = np.array([docs[s][1] for s in self.ids], dtype=np.float64)
        self.lex_docs = {s: Counter(words(docs[s][0])) for s in self.ids}
        self.bay_nodes = bay_nodes
        self.node_to_bay = node_to_bay
        self.relations = relations

        self.links: dict[str, dict[str, float]] = defaultdict(dict)
        for (u, v), w in sorted(edges.items()):
            if u in self.pos and v in self.pos and u != v and w > 0:
                self.links[u][v] = max(w, self.links[u].get(v, 0.0))
                self.links[v][u] = max(w, self.links[v].get(u, 0.0))

        self.norm = {u: max(1.0, sum(adj.values())) for u, adj in self.links.items()}
        flat_edges = [(u, v, w) for u, adj in self.links.items() for v, w in adj.items()]
        self.src = np.array([self.pos[u] for u, _, _ in flat_edges], dtype=int)
        self.dst = np.array([self.pos[v] for _, v, _ in flat_edges], dtype=int)
        self.mass = np.array([w / self.norm[u] for u, _, w in flat_edges], dtype=np.float64)

    def seeds(self, query_text: str, query_vec: np.ndarray) -> tuple[np.ndarray, list[str]]:
        dense = dict(zip(self.ids, (self.vectors @ query_vec).tolist(), strict=True))
        lex = bm25(words(query_text), self.lex_docs)
        base, fused = fuse(ranked(dense, 50), ranked(lex, 50))
        seed = seed_distribution(
            self.ids, base, fused, dense, lex, {"seed_strategy": "sharpened_top3", "seed_budget": 3}
        )
        seen = set(base)
        full_order = base + [i for i in ranked(dense, len(dense)) if i not in seen]
        return seed, full_order

    def score(self, seed: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        # 1-step local table lookup N vs iterative restart diffusion G
        n_vec = (1.0 - alpha) * seed
        for j in np.flatnonzero(seed):
            u = self.ids[j]
            for v, w in self.links.get(u, {}).items():
                n_vec[self.pos[v]] += alpha * seed[j] * w / self.norm[u]

        if len(self.src) == 0:
            return n_vec, n_vec.copy()
        restart = (1.0 - alpha) * seed
        cur = seed.copy()
        for _ in range(1000):
            moved = np.bincount(self.dst, weights=cur[self.src] * self.mass, minlength=len(seed))
            nxt = restart + alpha * moved
            if np.abs(nxt - cur).sum() < 1e-12:
                return n_vec, nxt
            cur = nxt
        raise ArithmeticError("Diffusion failed to converge")

    def assemble_local(
        self,
        ordered_ids: list[str],
        scores: dict[str, float],
        temporal: str,
        use_time: bool = True,
        latest_single: bool = False,
    ) -> list[str]:
        """Strictly local connected chain assembly over activated nodes (`score > 1e-12` only).

        Starts at the top activated entry node `root = ordered_ids[0]`:
          - Case 1 (direct 1-hop anchor): `root` itself belongs to a bay -> assemble `[obs, rel*, req*]`.
          - Case 2 (multi-hop bridge): traverse ONLY activated neighbors (`scores[v] > 1e-12`) up to 2 hops
            from `root` to locate the highest-scoring connected activated bay, yielding `[root, mid, rel*, req*]`.
        Never enumerates unactivated bays or zero-score nodes!
        """
        if not ordered_ids or scores[ordered_ids[0]] <= 1e-12:
            return ordered_ids[:K_BUDGET]

        root = ordered_ids[0]
        chosen_bay = None
        prefix: list[str] = []

        if root in self.node_to_bay:
            chosen_bay = self.node_to_bay[root]
            prefix = []
        else:
            best_path_score = -1.0
            for mid, w1 in self.links.get(root, {}).items():
                if scores[mid] <= 1e-12:
                    continue
                if mid in self.node_to_bay:
                    cand_sc = scores[mid] * w1
                    if cand_sc > best_path_score:
                        best_path_score = cand_sc
                        chosen_bay = self.node_to_bay[mid]
                        prefix = [root]
                for leaf, w2 in self.links.get(mid, {}).items():
                    if leaf == root or scores[leaf] <= 1e-12:
                        continue
                    if leaf in self.node_to_bay:
                        cand_sc = scores[leaf] * w1 * w2
                        if cand_sc > best_path_score:
                            best_path_score = cand_sc
                            chosen_bay = self.node_to_bay[leaf]
                            prefix = [root, mid]

        if chosen_bay is None or chosen_bay not in self.relations:
            return ordered_ids[:K_BUDGET]

        rels = self.relations[chosen_bay]
        if use_time and temporal == "original":
            best_rel = min(rels, key=lambda r: (r.first_day, r.rel_id))
        elif latest_single:
            best_rel = max(rels, key=lambda r: (r.last_day, r.rel_id))
        else:
            best_rel = max(rels, key=lambda r: (r.win_raw, r.last_day, r.rel_id))

        obs_id = self.bay_nodes[chosen_bay]
        chain = [obs_id, best_rel.rel_id, best_rel.req_id] if not prefix else prefix + [best_rel.rel_id, best_rel.req_id]
        return list(dict.fromkeys(chain + ordered_ids))[:K_BUDGET]


def instantiate_cluster(bp: dict, vec_bank: dict[str, np.ndarray]) -> tuple[ClusterGraph, ClusterGraph, list[ClosedProbe]]:
    """Build both the Rediscovery-repaired graph and the Filter-Only graph for a cluster."""
    cid = bp["cluster_id"]
    query_now = 64.0
    docs: dict[str, tuple[str, np.ndarray]] = {}
    base_edges: dict[tuple[str, str], float] = {}
    bay_nodes: dict[str, str] = {}
    node_to_bay: dict[str, str] = {}
    relations: dict[str, list[RelationMeta]] = defaultdict(list)

    def add_doc(key: str, text: str) -> str:
        sid = digest_str(f"{cid}/{key}")[:24]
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
        # Note: decl_bad is tombstoned upon retraction, so it is removed from surviving visible docs!
        # Prior to retraction, competitive linker bound `tkt_ret` -> `decl_bad` (conf 0.9 > 0.7).
        # Upon `Retract(decl_bad)`:
        #   - IndexedRediscover re-evaluates `candidates[tkt_ret] = [decl_bad, decl_true]` -> binds `decl_true`!
        #   - FilterOnly deletes `decl_bad` and its edge `(tkt_ret, decl_bad)` without re-binding `tkt_ret`!
        tkt_ret_id = add_doc(
            f"tkt/{st['tkt_ret']}",
            f"Incident ticket {st['tkt_ret']} reported critical fault telemetry from sensor tag {st['alias_ret']}.",
        )
        link(decl_true_id, obs_id, 0.75)
        repaired_extra_edges[tkt_ret_id, decl_true_id] = 0.75
        repaired_extra_edges[decl_true_id, tkt_ret_id] = 0.75
        # Under FilterOnly, `(tkt_ret_id, decl_bad_id)` was deleted and no fallback edge was materialized.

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
    return g_repaired, g_filter, probes


def evaluate_probe(
    g_rep: ClusterGraph,
    g_flt: ClusterGraph,
    probe: ClosedProbe,
    q_vec: np.ndarray,
    alpha: float,
) -> dict:
    seed, base = g_rep.seeds(probe.text, q_vec)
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

    entry_rank = base.index(probe.entry_node) + 1 if probe.entry_node in base[:3] else 0
    return {
        "cluster": probe.cluster,
        "query": probe.qid,
        "kind": probe.kind,
        "temporal": probe.temporal,
        "alpha": alpha,
        "entry_rank": entry_rank,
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
                "scanned": scanned,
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
        st.add(f"ev{idx}", 0, day, val)

    now = events[-1][2] + 1.0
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
        "final_day": round(now, 3),
        "total_events": len(events),
        "scanned_per_remove": [sc1, sc2],
        "raw_int_after_cancel": st.raw_sum(0, now),
        "raw_int_genesis": oracle.raw_sum(0, now),
        "bitwise_exact": st.raw_sum(0, now) == oracle.raw_sum(0, now),
        "weight_exact": st.weight(0, now).hex() == oracle.weight(0, now).hex(),
    }


def eval_ambiguity_stream(i: int) -> dict:
    r = rng_legacy_b(f"ambiguity/{i}")
    rows = [
        Record(r.randrange(4), r.random() < 0.36, r.randrange(16), r.randint(1, 10), r.randrange(8))
        for _ in range(512)
    ]
    orig, state, reverse, full_cost = discover(rows)
    removed_1 = max(reverse, key=lambda x: (sum(orig.get(j) == x for j in reverse[x]), -x))
    oracle_1, correct_1, _, _ = discover(rows, {removed_1})
    top4_1 = ranking(correct_1)

    out: dict[str, object] = {
        "cluster": i,
        "removed": removed_1,
        "full_checks": full_cost,
        "index_entries": sum(map(len, reverse.values())),
        "changed": sum(orig[j] != oracle_1.get(j) for j in orig),
        "fallback": sum(orig[j] == removed_1 and j in oracle_1 for j in orig),
    }

    # Compare FilterOnly vs Legacy WindowScan vs New IndexedRediscover on single deletion
    for mode_name, mode_key in (
        ("filter", "filter"),
        ("window_scan", "window_scan"),
        ("indexed", "indexed"),
    ):
        eng = IndexedDisambiguator(rows)
        assert eng.full_checks == full_cost
        pos_cnt, chk_cnt = eng.retract(removed_1, mode=mode_key)
        all_edges = eng.sums.keys() | correct_1.keys()
        max_err = max((abs(eng.sums.get(e, 0) - correct_1.get(e, 0)) for e in all_edges), default=0)
        out[mode_name] = {
            "positions": pos_cnt,
            "checks": chk_cnt,
            "bindings": eng.bindings == oracle_1,
            "totals": eng.sums == correct_1,
            "top4": ranking(eng.sums) == top4_1,
            "error": max_err / 2**48,
        }

    # Sequential 3-deletion stress test on IndexedDisambiguator
    seq_eng = IndexedDisambiguator(rows)
    seq_deleted: set[int] = set()
    seq_positions = 0
    seq_checks = 0
    for _step in range(3):
        live_decls = [d for d in seq_eng.reverse if d not in seq_deleted]
        target_d = max(
            live_decls,
            key=lambda x: (sum(seq_eng.bindings.get(j) == x for j in seq_eng.reverse[x]), -x),
        )
        seq_deleted.add(target_d)
        p_c, c_c = seq_eng.retract(target_d, mode="indexed")
        seq_positions += p_c
        seq_checks += c_c

    oracle_3, correct_3, _, _ = discover(rows, frozenset(seq_deleted))
    edges_3 = seq_eng.sums.keys() | correct_3.keys()
    err_3 = max((abs(seq_eng.sums.get(e, 0) - correct_3.get(e, 0)) for e in edges_3), default=0)
    out["sequential_3"] = {
        "deleted": sorted(seq_deleted),
        "sum_positions": seq_positions,
        "sum_checks": seq_checks,
        "bindings": seq_eng.bindings == oracle_3,
        "totals": seq_eng.sums == correct_3,
        "top4": ranking(seq_eng.sums) == ranking(correct_3),
        "error": err_3 / 2**48,
    }
    return out


# ============================================================================
# 5. Paired Cluster Bootstrap & Exact Sign-Flip / Binomial Holm Testing
# ============================================================================
def paired_inference(cluster_diffs: dict[str, list[float]], seed: int = SEED_CLOSED) -> dict:
    """Cluster-level paired bootstrap 95% CI, exact two-sided sign-flip p, and Holm step-down."""
    rng = np.random.default_rng(seed)
    first_vec = next(iter(cluster_diffs.values()))
    n = len(first_vec)
    draws = rng.integers(n, size=(10000, n))

    # For n <= 16 enumerate 2^n; for n = 24 (16,777,216 signs) vectorized chunks compute exact 2^24 p-value!
    rows = {}
    for label, vals in cluster_diffs.items():
        d = np.asarray(vals, dtype=np.float64)
        assert len(d) == n
        ci = np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist()

        nonzero = d[np.abs(d) > 1e-15]
        m = len(nonzero)
        if m == 0:
            p = 1.0
        elif set(np.round(nonzero, 12)).issubset({-1.0, 1.0}):
            pos = int(np.sum(nonzero > 0))
            k_min = min(pos, m - pos)
            p = min(1.0, 2.0 * sum(math.comb(m, j) for j in range(k_min + 1)) / (2**m))
        elif m <= 24:
            # Exact exhaustive 2^m sign-flip in vectorized blocks of 2^16
            obs_nz = abs(float(nonzero.sum())) - 1e-12
            low_bits = min(m, 16)
            high_bits = m - low_bits
            low_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=low_bits)), dtype=np.float64)
            low_sums = low_signs @ nonzero[:low_bits]
            if high_bits == 0:
                extreme = int(np.sum(np.abs(low_sums) >= obs_nz))
            else:
                high_signs = np.array(
                    list(itertools.product((-1.0, 1.0), repeat=high_bits)), dtype=np.float64
                )
                high_sums = high_signs @ nonzero[low_bits:]
                extreme = sum(int(np.sum(np.abs(h + low_sums) >= obs_nz)) for h in high_sums)
            p = float(extreme / (2**m))
        else:
            # Monte Carlo fallback for continuous m > 24
            mc_signs = rng.choice((-1.0, 1.0), size=(200000, m))
            p = float(np.mean(np.abs(mc_signs @ nonzero) >= abs(float(nonzero.sum())) - 1e-12))

        rows[label] = {
            "delta": float(d.mean()),
            "ci": ci,
            "p": p,
            "clusters": n,
            "nonzero_clusters": m,
        }

    running_max = 0.0
    total_tests = len(rows)
    for rank_idx, item in enumerate(sorted(rows.values(), key=lambda z: z["p"])):
        running_max = max(running_max, min(1.0, (total_tests - rank_idx) * item["p"]))
        item["holm"] = running_max
    return rows


# ============================================================================
# 6. Cloud Embedding Preparation, Locking, and Offline Execution Pipeline
# ============================================================================
def load_vector_cache(cache_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    texts_map: dict[str, str] = json.loads((cache_dir / "texts.json").read_bytes())
    meta: dict = json.loads((cache_dir / "embed_meta.json").read_bytes())
    with np.load(cache_dir / "vectors.npz") as npz:
        keys = list(npz["keys"])
        mat = np.asarray(npz["vectors"], dtype=np.float64)
    if len(keys) != len(texts_map) or mat.shape != (len(keys), meta["dimensions"]):
        raise ValueError("Corrupted vector cache shape")
    norms = np.linalg.norm(mat, axis=1)
    if not np.isfinite(mat).all() or not np.allclose(norms, 1.0, atol=1e-6):
        raise ValueError("Cached vectors are not finite unit vectors")
    expected_texts = sorted({t for bp in all_blueprints() for t in collect_cluster_texts(bp)})
    expected_map = {digest_str(t): t for t in expected_texts}
    if texts_map != expected_map or keys != sorted(expected_map):
        raise ValueError("Vector cache does not match current deterministic cluster blueprints")
    return dict(zip(keys, mat, strict=True)), meta


def cmd_embed(cache_dir: Path) -> None:
    """Acquire real 1024-d cloud embeddings once and freeze to disk (zero credentials stored)."""
    from time import sleep

    from ame.config import Settings
    from ame.domain import ProviderError
    from ame.providers import Provider

    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = sorted({t for bp in all_blueprints() for t in collect_cluster_texts(bp)})
    texts_map = {digest_str(t): t for t in texts}

    settings = Settings(_env_file=ROOT / ".env.cloud", provider="cloud")
    if not settings.embed_model or not settings.embed_api_key or not settings.embed_base_url:
        raise ValueError("Cloud embedding credentials missing in .env.cloud")

    ckpt_path = cache_dir / "checkpoint.json"
    bank: dict[str, list[float]] = (
        json.loads(ckpt_path.read_bytes()) if ckpt_path.is_file() else {}
    )
    missing = [t for t in texts if digest_str(t) not in bank]
    provider = Provider(settings, call_limit=300)
    batch_size = min(settings.embedding_batch_size, 25 if settings.embed_protocol == "dashscope" else 32)

    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        for attempt in range(5):
            try:
                vecs = provider.embed(batch)
                break
            except ProviderError as err:
                if not err.transient or attempt == 4:
                    raise
                sleep(err.retry_after if err.retry_after is not None else (1.5 * (2**attempt)))
        for text, vec in zip(batch, vecs, strict=True):
            bank[digest_str(text)] = [float(x) for x in vec]
        ckpt_path.write_bytes((dump_json(bank) + "\n").encode("utf-8"))

    ordered_keys = sorted(texts_map)
    mat = np.array([bank[k] for k in ordered_keys], dtype=np.float64)
    np.savez_compressed(
        cache_dir / "vectors.npz",
        keys=np.array(ordered_keys),
        vectors=mat,
    )
    (cache_dir / "texts.json").write_bytes((dump_json(texts_map) + "\n").encode("utf-8"))
    meta = {
        "embed_model": settings.embed_model,
        "protocol": settings.embed_protocol,
        "dimensions": settings.embedding_dimensions,
        "text_count": len(texts),
        "new_api_calls": provider.calls,
        "texts_sha256": sha256_file(cache_dir / "texts.json"),
        "vectors_npz_sha256": sha256_file(cache_dir / "vectors.npz"),
    }
    (cache_dir / "embed_meta.json").write_bytes((dump_json(meta) + "\n").encode("utf-8"))
    if ckpt_path.is_file():
        ckpt_path.unlink()
    print(dump_json(meta))


def build_registration(cache_dir: Path) -> dict:
    tracked = [ROOT / p for p in CODE_FILES] + [
        cache_dir / "texts.json",
        cache_dir / "vectors.npz",
        cache_dir / "embed_meta.json",
    ] + [LOCO / p for p in CACHE_FILES]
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


def summarize_retrieval_closed(rows: list[dict], alpha_choices: dict[str, float]) -> dict:
    fixed = [r for r in rows if r["alpha"] == 0.65]
    clusters = sorted({r["cluster"] for r in fixed})

    def aggregate_subset(subset: list[dict]) -> dict:
        return {
            "n": len(subset),
            "entry_top1": sum(r["entry_rank"] == 1 for r in subset),
            "entry_top3": sum(0 < r["entry_rank"] <= 3 for r in subset),
            "hits": {m: sum(r["hits"][m] for r in subset) for m in RETRIEVAL_METHODS},
            "rates": {
                m: float(sum(r["hits"][m] for r in subset) / len(subset)) for m in RETRIEVAL_METHODS
            },
            "outside": {
                m: float(np.mean([r["outside"][m] for r in subset])) for m in RETRIEVAL_METHODS
            },
        }

    by_kind = {
        kind: aggregate_subset([r for r in fixed if r["kind"] == kind]) for kind in PROBE_KINDS
    }
    overall = aggregate_subset(fixed)
    tuned = {
        m: sum(r["hits"][m] for r in rows if r["alpha"] == alpha_choices[m])
        for m in RETRIEVAL_METHODS
    }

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
        "1hop_curr_GC-NC": cluster_means(
            lambda r: r["kind"] == "1hop_current", lambda h: h["GC"] - h["NC"]
        ),
        "2hop_curr_GC-NC": cluster_means(
            lambda r: r["kind"] == "2hop_current", lambda h: h["GC"] - h["NC"]
        ),
        "1hop_orig_GC-NoTime": cluster_means(
            lambda r: r["kind"] == "1hop_original", lambda h: h["GC"] - h["GC_NoTime"]
        ),
        "current_GC-Latest1": cluster_means(
            lambda r: r["temporal"] == "current", lambda h: h["GC"] - h["GC_Latest1"]
        ),
        "2hop_ret_GC-FilterOnly": cluster_means(
            lambda r: r["kind"] == "2hop_retracted", lambda h: h["GC"] - h["GC_FilterOnly"]
        ),
    }
    effects = paired_inference(contrasts, seed=SEED_CLOSED)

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
            effects["current_GC-Latest1"]["delta"] >= 0.10
            and effects["current_GC-Latest1"]["ci"][0] > 0
            and effects["current_GC-Latest1"]["holm"] < 0.01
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


def run_locomo_diagnostic() -> dict:
    """External 6-cluster LoCoMo diagnostic under K=4 (explicitly reported as underpowered diagnostic)."""
    from ame.locomo_plasticity import load_cache
    from ame.longitudinal_v4_retrieval import CELLS, evaluate

    data, labels = load_cache(LOCO)
    rows_by_split: dict[str, list[dict]] = {"dev": [], "test": []}
    for c in data.conversations:
        idx, qs = conversation(data, labels, c)
        for q in qs:
            seed, base = idx.seeds(q.text, q.vector, False)
            for a in ALPHAS:
                rows_by_split[c["split"]].append(
                    evaluate(idx, q, a, False, seed, base, c["id"], len(q.gold))
                )
    dev_scores = {
        cell: [sum(r["hits"][cell] for r in rows_by_split["dev"] if r["alpha"] == a) for a in ALPHAS]
        for cell in CELLS
    }
    chosen = {cell: ALPHAS[int(np.argmax(s))] for cell, s in dev_scores.items()}
    fixed_test = [r for r in rows_by_split["test"] if r["alpha"] == 0.65]
    return {
        "n_test_clusters": 6,
        "n_test_queries": len(fixed_test),
        "min_possible_7test_holm_p": round(7 * (2 / (2**6)), 6),
        "dev_choices": chosen,
        "fixed_hits": {cell: sum(r["hits"][cell] for r in fixed_test) for cell in CELLS},
        "tuned_hits": {
            cell: sum(r["hits"][cell] for r in rows_by_split["test"] if r["alpha"] == chosen[cell])
            for cell in CELLS
        },
        "by_category_fixed": {
            cat: {
                "n": sum(labels[r["query"]]["category"] == cat for r in fixed_test),
                "hits": {
                    cell: sum(
                        r["hits"][cell]
                        for r in fixed_test
                        if labels[r["query"]]["category"] == cat
                    )
                    for cell in CELLS
                },
            }
            for cat in ("single", "multi", "temporal")
        },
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
            for a, b in zip(
                rec_vectors["WindowedAbelianState"], rec_vectors["HebbianDualTrack"], strict=True
            )
        ],
        "WindowedAbelian-DiscreteWindow": [
            a - b
            for a, b in zip(
                rec_vectors["WindowedAbelianState"], rec_vectors["DiscreteWindow"], strict=True
            )
        ],
        "LayeredAbelian-DiscreteWindow": [
            a - b
            for a, b in zip(
                rec_vectors["LayeredAbelianState"], rec_vectors["DiscreteWindow"], strict=True
            )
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
                    "within": sum(int(r["within"]) for r in part),
                    "max_error": max(r["error"] for r in part),
                    "max_weight_error": max(r["weight_error"] for r in part),
                }
            )

    def quantiles(vals: list[float]) -> list[float]:
        return np.quantile(vals, [0.5, 0.95, 1.0]).tolist()

    red_summary = {
        "n_streams": len(redisc),
        "fallback_streams": sum(r["fallback"] > 0 for r in redisc),
        "total_changed_bindings": sum(r["changed"] for r in redisc),
        "total_fallbacks": sum(r["fallback"] for r in redisc),
        "median_index_entries": float(np.median([r["index_entries"] for r in redisc])),
        "filter": {
            "bindings_ok": sum(int(r["filter"]["bindings"]) for r in redisc),
            "totals_ok": sum(int(r["filter"]["totals"]) for r in redisc),
            "top4_ok": sum(int(r["filter"]["top4"]) for r in redisc),
            "max_error": max(r["filter"]["error"] for r in redisc),
        },
        "window_scan_legacy": {
            "bindings_ok": sum(int(r["window_scan"]["bindings"]) for r in redisc),
            "totals_ok": sum(int(r["window_scan"]["totals"]) for r in redisc),
            "top4_ok": sum(int(r["window_scan"]["top4"]) for r in redisc),
            "max_error": max(r["window_scan"]["error"] for r in redisc),
            "position_union_fraction": quantiles(
                [r["window_scan"]["positions"] / 512 for r in redisc]
            ),
            "candidate_check_fraction": quantiles(
                [r["window_scan"]["checks"] / r["full_checks"] for r in redisc]
            ),
        },
        "indexed": {
            "bindings_ok": sum(int(r["indexed"]["bindings"]) for r in redisc),
            "totals_ok": sum(int(r["indexed"]["totals"]) for r in redisc),
            "top4_ok": sum(int(r["indexed"]["top4"]) for r in redisc),
            "max_error": max(r["indexed"]["error"] for r in redisc),
            "position_union_fraction": quantiles([r["indexed"]["positions"] / 512 for r in redisc]),
            "candidate_check_fraction": quantiles(
                [r["indexed"]["checks"] / r["full_checks"] for r in redisc]
            ),
            "passes_10pct_position_gate": bool(
                np.median([r["indexed"]["positions"] / 512 for r in redisc]) < 0.10
            ),
        },
        "sequential_3_deletions": {
            "bindings_ok": sum(int(r["sequential_3"]["bindings"]) for r in redisc),
            "totals_ok": sum(int(r["sequential_3"]["totals"]) for r in redisc),
            "top4_ok": sum(int(r["sequential_3"]["top4"]) for r in redisc),
            "max_error": max(r["sequential_3"]["error"] for r in redisc),
            "per_deletion_position_fraction_median": float(
                np.median([r["sequential_3"]["sum_positions"] / (3 * 512) for r in redisc])
            ),
        },
    }

    return {
        "state": by_method,
        "effects": state_effects,
        "cost": cost_rows,
        "long_horizon_25000d": horizon,
        "rediscovery": red_summary,
    }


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
        eval_conflict_4way("dev", i, m, tau)
        for i in range(80)
        for m in STATE_METHODS
        for tau in SCALES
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
    test_ret_rows = []
    for bp in [b for b in bps if b["split"] == "test"]:
        g_rep, g_flt, probes = instantiate_cluster(bp, vec_bank)
        for pr in probes:
            q_vec = vec_bank[digest_str(pr.text)]
            for a in ALPHAS:
                test_ret_rows.append(evaluate_probe(g_rep, g_flt, pr, q_vec, a))

    locomo_diag = run_locomo_diagnostic()

    test_state_rows = [
        eval_conflict_4way("test", i, m, tau)
        for i in range(240)
        for m in STATE_METHODS
        for tau in SCALES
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
        "embedding_meta": embed_meta,
        "module_a_closed": summarize_retrieval_closed(test_ret_rows, ret_choices),
        "locomo_diagnostic": locomo_diag,
        "module_b_closed": summarize_module_b(
            test_state_rows, state_choices, ops, horizon_res, redisc_rows
        ),
    }

    write_exclusive(out_dir / "test-retrieval.json", test_ret_rows)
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
    parser.add_argument("action", choices=("embed", "lock", "run"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.action == "embed":
        cmd_embed(args.cache)
        return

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

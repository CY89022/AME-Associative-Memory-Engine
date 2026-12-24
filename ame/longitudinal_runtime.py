"""Gold-blind runtime: only immutable visible messages and shared embeddings enter here.

Controlled grammar extraction is shared by every method. Unknown sentences produce
no fact. Evidence matching uses subject anchors in the source text, not benchmark IDs.
"""

import hashlib
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ame.algorithms import bm25, fuse, normalize_vector, ranked
from ame.math_experiments import build_kernel
from ame.plasticity import (
    EligibilityBuffer,
    PlasticityEvent,
    PlasticityLedger,
    apply_plasticity_step,
    compute_evidence_gate,
    decay_weight,
    ungated_hebbian_step,
)


@dataclass(frozen=True)
class VisibleEvent:
    id: str
    time: float
    kind: str
    role: str
    text: str


@dataclass(frozen=True)
class Fact:
    id: str
    source: str
    time: float
    text: str
    subject: str
    predicate: str
    object: str
    polarity: int = 1

    @property
    def entities(self):
        return frozenset((self.subject, self.object))


def tokens(text):
    stop = {"the", "i", "at", "for", "a", "to", "of", "which", "original", "restriction", "applies",
            "did", "does", "could", "and", "imply", "now", "on", "from", "please", "is"}
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop]


def offline_vector(text, dimensions=256):
    """Hash bag-of-concepts channel, derived only from text; no hand-set gold similarities."""
    vector = np.zeros(dimensions, dtype=np.float64)
    aliases = {"buy": "bought", "use": "uses", "used": "uses", "requires": "restriction"}
    for token in tokens(text):
        token = aliases.get(token, token)
        digest = hashlib.sha256(token.encode()).digest()
        vector[int.from_bytes(digest[:4], "big") % dimensions] += 1
    if not vector.any():
        vector[0] = 1
    return normalize_vector(vector)


def extract(event):
    """Return facts and source-visible directives; no gold/annotation argument exists."""
    if event.role != "user" or event.kind != "message":
        return [], None
    text = event.text
    retract = re.fullmatch(r"Please (?:retract|delete) message ([a-z0-9]+)\.", text)
    if retract:
        return [], ("delete", retract[1])
    state = re.fullmatch(r"From now on, (\w+) uses (\w+) instead of (\w+)\.", text)
    patterns = (
        (r"At (\w+), I observed (\w+)\.", "observed", 1),
        (r"The (\w+) protocol requires (.+)\.", "requires", 1),
        (r"The (\w+) advertises (\w+)\.", "advertises", 1),
        (r"I used the (\w+) protocol for (\w+)\.", "uses", 1),
        (r"I did not use the (\w+) protocol for (\w+)\.", "uses", -1),
        (r"I bought (\w+) at (\w+)\.", "bought", 1),
        (r"I did not buy (\w+) at (\w+)\.", "bought", -1),
        (r"The owner announced (\w+) at (\w+)\.", "announced", 1),
    )
    if state:
        fact = Fact(event.id + ":0", event.id, event.time, text, state[1], "uses", state[2])
        return [fact], ("state", state[1], state[2], state[3])
    for pattern, predicate, polarity in patterns:
        match = re.fullmatch(pattern, text)
        if match:
            a, b = match.groups()
            if predicate in {"uses", "bought", "announced"}:
                a, b = b, a
            return [Fact(event.id + ":0", event.id, event.time, text, a, predicate, b, polarity)], None
    return [], None


def entail(facts, claim, now, valid):
    """Identical evaluative rule for ALL methods, with positive and negative controls."""
    bound = [f for f in facts if (f.subject, f.predicate, f.object) == tuple(claim)
             and f.time <= now and valid(f, now)]
    # Explicit negative evidence defeats unsupported positive assertion; conflict abstains.
    strict = bool(bound) and any(f.polarity == 1 for f in bound) and not any(f.polarity == -1 for f in bound)
    negative = any(f.polarity == -1 for f in bound)
    # Deliberately unsafe diagnostic: mixes arguments/polarity/time across events.
    bag = set().union(*(set((f.subject, f.predicate, f.object)) for f in facts)) if facts else set()
    loose = set(claim) <= bag
    return dict(strict=strict, explicit_negative=negative, cross_event_bag=loose)


def propagate(kernel, seed):
    """Same restart recurrence as math_experiments, without quadratic diagnostic/ranking traces."""
    state = seed.copy()
    for iteration in range(1, 1001):
        following = 0.35 * seed + (0.65 * state[:, None] * kernel).sum(axis=0)
        delta = np.linalg.norm(following - state, ord=1)
        state = following
        if delta < 1e-12:
            return state, iteration
    raise ValueError("diffusion_not_converged")


def seed_distribution(ids, hybrid_ids, hybrid, dense, lex, config):
    """Shared graph seed policy; the absent-policy branch preserves historical arithmetic."""
    strategy = config.get("seed_strategy", "rrf_top3")
    if strategy not in {"rrf_top3", "anchor_top1", "sharpened_top3"}:
        raise ValueError("unknown_seed_strategy")
    count = 1 if strategy == "anchor_top1" else config["seed_budget"]
    selected = hybrid_ids[:count]
    if strategy != "sharpened_top3":
        selected_seeds = set(selected)
        seed = np.array([hybrid.get(i, 0) if i in selected_seeds else 0 for i in ids])
        if seed.sum():
            seed /= seed.sum()
        return seed
    seed = np.zeros(len(ids), dtype=np.float64)
    if not selected:
        return seed

    def normalize(channel):
        values = [channel.get(i, 0.0) for i in ids]
        low, high = min(values), max(values)
        return {i: (channel.get(i, 0.0) - low) / (high - low) if high > low else 0.0
                for i in selected}

    dn, ln = normalize(dense), normalize(lex)
    logits = 10.0 * np.array([0.5 * dn[i] + 0.5 * ln[i] for i in selected])
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    locations = {nid: j for j, nid in enumerate(ids)}
    for nid, weight in zip(selected, weights, strict=True):
        seed[locations[nid]] = weight
    return seed


class Memory:
    def __init__(self, method, config, vectors):
        self.method, self.config = method, dict(config)
        self.vectors = {key: np.asarray(value, dtype=np.float64) for key, value in vectors.items()}
        self.facts = {}
        self.states = []
        self.deleted = set()
        self.ledger = PlasticityLedger()
        self.eligibility = EligibilityBuffer(config["eligibility_window"])
        self.events = []
        self.ungated = {}
        self.naive = None
        self.naive_time = None
        self.timings = []
        self.deletion_stats = []
        self.received = []
        self._edges = set()
        self._base_cache = {}
        self._structure_cache = {}

    @property
    def learns(self):
        return self.method.startswith("ours_")

    def valid(self, fact, now):
        if fact.source in self.deleted or fact.time > now:
            return False
        if fact.predicate == "uses":
            states = [(e, directive) for e, directive in self.states
                      if e.id not in self.deleted and e.time <= now and directive[1] == fact.subject]
            if states:
                event, directive = max(states, key=lambda pair: (pair[0].time, pair[0].id))
                if fact.time < event.time and fact.object != directive[2]:
                    return False
        return True

    @staticmethod
    def structural(a, b):
        if a.id == b.id:
            return 0.0
        return 1.0 if a.source == b.source else (0.55 if a.entities & b.entities else 0.0)

    def assoc(self, ids, now):
        if self.method == "ungated_hebbian":
            weights = self.ungated
        elif self.naive is not None:
            weights = {edge: decay_weight(w, now - self.naive_time, self.ledger.params.tau_decay)
                       for edge, w in self.naive.items()}
        else:
            return self.ledger.associative_matrix(ids, now)
        return np.array([[weights.get((a, b), 0.0) for b in ids] for a in ids], dtype=np.float64)

    def append(self, event):
        self.events.append(event)
        self._edges.add((event.src, event.dst))
        self.ledger.append(event)
        if self.naive is not None:
            dt = event.timestamp - self.naive_time
            self.naive = {edge: decay_weight(w, dt, self.ledger.params.tau_decay)
                          for edge, w in self.naive.items()}
            edge = (event.src, event.dst)
            self.naive[edge] = apply_plasticity_step(self.naive.get(edge, 0), 0, event.polarity,
                                                    event.gate, self.ledger.params)
            self.naive_time = event.timestamp

    def learn_relation(self, event, left, right, polarity):
        if not self.learns or (polarity < 0 and self.method == "ours_no_anti_hebbian"):
            return
        # Retrieval of endpoint subjects from THIS evidence text activates the short-lived trace.
        # Query history is never a prerequisite: it cannot create counterfactual learning dependencies.
        anchors = {left, right}
        matches = [f for f in self.facts.values() if f.subject in anchors
                   and f.predicate in {"observed", "requires"} and self.valid(f, event.time)]
        self.eligibility.record({f.id: 1.0 for f in matches}, event.time)
        eligible = self.eligibility.eligible_nodes(event.time)
        for a, b in itertools.product(matches, repeat=2):
            if a.subject != left or b.subject != right or a.id not in eligible or b.id not in eligible:
                continue
            gate = compute_evidence_gate(event.role, {a.source}, {b.source}, event.id,
                                         has_structural_edge=bool(self.structural(a, b)))
            if not gate:
                continue
            for src, dst in ((a, b), (b, a)):
                pe = PlasticityEvent(f"{event.id}/{src.id}/{dst.id}/{polarity}", src.id, dst.id,
                                     event.time, polarity, gate, (src.source, dst.source, event.id))
                self.append(pe)

    def ingest(self, event):
        self.received.append(event.id)
        facts, directive = extract(event)
        if directive and directive[0] == "delete":
            source = directive[1]
            self.deleted.add(source)
            start = perf_counter()
            if self.method == "ours_naive_unlearn":
                # Cumulative subtraction is evaluated against an untombstoned event ledger.
                self.naive = self.ledger.naive_subtract_weights(self.deleted, event.time)
                self.naive_time = event.time
                stats = dict(inspected_events=self.ledger.total_events, total_events=self.ledger.total_events,
                             affected_edges=0, total_edges=0)
            else:
                stats = self.ledger.retract_source(source)
            self.timings.append(dict(operation="source_retraction", seconds=perf_counter() - start))
            self.deletion_stats.append(dict(source=source, **stats))
            self.ungated = {edge: w for edge, w in self.ungated.items()
                            if all(self.facts[n].source not in self.deleted for n in edge)}
            return directive
        if directive and directive[0] == "state":
            self.learn_relation(event, directive[1], directive[3], -1)
            self.learn_relation(event, directive[1], directive[2], 1)
            self.states.append((event, directive))
        else:
            for fact in facts:
                if fact.predicate == "uses":
                    self.learn_relation(event, fact.subject, fact.object, fact.polarity)
        self.facts.update({f.id: f for f in facts})
        return directive

    def query(self, event):
        self.received.append(event.id)
        start = perf_counter()
        # Common visibility/time policy across all eight methods avoids weakening static baselines.
        facts = [f for f in self.facts.values() if self.valid(f, event.time)]
        ids = sorted(f.id for f in facts)
        if len(ids) > self.config["candidate_budget"]:
            raise ValueError("candidate_budget_exceeded")
        cache_key = (tuple(ids), event.text, self.vectors[event.id].tobytes())
        if cache_key not in self._base_cache:
            dense = {i: max(0.0, float(np.dot(self.vectors[event.id], self.vectors[self.facts[i].source])))
                     for i in ids}
            lex = bm25(tokens(event.text), {i: Counter(tokens(self.facts[i].text)) for i in ids})
            dense_ids = ranked({i: s for i, s in dense.items() if s > 0}, len(ids))
            hybrid_ids, hybrid = fuse(dense_ids, ranked(lex, len(ids)))
            self._base_cache[cache_key] = (dense, hybrid_ids, hybrid, lex)
        dense, hybrid_ids, hybrid, lex = self._base_cache[cache_key]
        scores = dense if self.method == "dense" else hybrid
        iterations = 0
        if self.method not in {"dense", "hybrid"} and ids:
            if tuple(ids) not in self._structure_cache:
                self._structure_cache[tuple(ids)] = np.array(
                    [[self.structural(self.facts[a], self.facts[b]) for b in ids] for a in ids])
            struct = self._structure_cache[tuple(ids)]
            weights = np.clip(struct + self.assoc(ids, event.time), 0, 1)
            kernel = build_kernel(weights, "row" if self.method == "ours_row_kernel"
                                  else self.config["kernel"])["kernel"]
            seed = seed_distribution(ids, hybrid_ids, hybrid, dense, lex, self.config)
            final, iterations = propagate(kernel, seed)
            scores = dict(zip(ids, final.tolist(), strict=True))
        chosen = ranked({i: s for i, s in scores.items() if s > 0}, self.config["k"])
        if self.method not in {"dense", "hybrid"} and hybrid_ids:
            # Identical single-item hybrid prefix protection for every graph method.
            prefix = hybrid_ids[:1]
            chosen = (prefix + [i for i in chosen if i not in prefix])[:self.config["k"]]
        self.eligibility.record({i: scores[i] for i in chosen}, event.time)
        if self.method == "ungated_hebbian":
            pairs = set(itertools.permutations(chosen, 2))
            for edge in sorted(self.ungated.keys() | pairs):
                self.ungated[edge] = ungated_hebbian_step(self.ungated.get(edge, 0), edge in pairs)
        self.timings.append(dict(operation="query", seconds=perf_counter() - start))
        return dict(ids=chosen, scores={i: scores[i] for i in chosen}, candidates=len(ids),
                    iterations=iterations)

    def state_matrix(self, ids, now):
        # Include zero rows for deleted endpoint nodes, so different node universes align explicitly.
        mat = self.assoc(ids, now)
        for j, nid in enumerate(ids):
            if nid not in self.facts or self.facts[nid].source in self.deleted:
                mat[j, :] = 0
                mat[:, j] = 0
        return mat

    def snapshot(self, now):
        edges = (self.ungated if self.method == "ungated_hebbian" else
                 self.naive if self.naive is not None else self._edges)
        result = {}
        for a, b in sorted(edges):
            if any(i not in self.facts or self.facts[i].source in self.deleted for i in (a, b)):
                continue
            if self.method == "ungated_hebbian":
                weight = self.ungated[a, b]
            elif self.naive is not None:
                weight = decay_weight(self.naive[a, b], now - self.naive_time, self.ledger.params.tau_decay)
            else:
                weight = self.ledger.weight(a, b, now)
            if weight > 0:
                result[f"{a}|{b}"] = float(weight)
        return result


def genesis(method, config, vectors, history, deleted):
    """Independent full stream re-execution, not replay of a previously produced event list."""
    memory = Memory(method, config, vectors)
    for event in history:
        if event.id in deleted:
            continue
        if event.kind == "query":
            memory.query(event)
        else:
            memory.ingest(event)
    return memory


def finite_mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None

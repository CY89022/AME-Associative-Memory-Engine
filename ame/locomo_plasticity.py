"""Read-only LoCoMo cache and label-blind, routing-independent write-time capture.

Nodes are original human dialogue turns / entity evidence clusters, not newly
extracted atomic propositions. Entity co-mention supports routing, not entailment.
"""

import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ame.algorithms import bm25, fuse, normalize_name, ranked, tokenize
from ame.associative_math import calibrate_seeds
from ame.plasticity import (
    EligibilityBuffer,
    PlasticityEvent,
    PlasticityLedger,
    compute_evidence_gate,
    decay_weight,
    ungated_hebbian_step,
)
from ame.research_retrieval_core import bounded_graph, spread, study_readout

METHODS = ("static_graph", "ungated_hebbian", "ours_row_kernel", "ours_naive_unlearn", "ours_full")
KS = (5, 10, 20)
CACHE_FILES = ("corpus.json", "queries.json", "labels.json", "mentions.json", "full-graphs.json",
               "vector-texts.json", "vectors.npz")
PRONOUNS = frozenset("i me my mine you your yours he him his she her hers it its we us our ours "
                    "they them their theirs someone everyone".split())
UNCERTAIN = re.compile(r"\b(if|maybe|might|could|would|wish|hope|not|never)\b|n't\b", re.I)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class CachedData:
    conversations: list
    queries: list
    mentions: dict
    graphs: dict
    vectors: dict
    hashes: dict


def load_cache(path):
    path = Path(path)
    hashes = {name: file_hash(path / name) for name in CACHE_FILES}
    documents = {name: json.loads((path / name).read_text(encoding="utf-8"))
                 for name in CACHE_FILES if name.endswith(".json")}
    with np.load(path / "vectors.npz", allow_pickle=False) as archive:
        matrix = np.asarray(archive["vectors"], dtype=np.float64)
    texts = documents["vector-texts.json"]
    if (matrix.shape != (len(texts), 1024) or len(set(texts)) != len(texts)
            or not np.isfinite(matrix).all()
            or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)):
        raise ValueError("invalid_cached_1024_vectors")
    vectors = dict(zip(texts, matrix, strict=True))
    conversations, queries = documents["corpus.json"], documents["queries.json"]
    all_ids = [n["id"] for c in conversations for n in c["nodes"]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("duplicate_cached_node")
    for c in conversations:
        if c["split"] not in {"dev", "test"}:
            raise ValueError("invalid_split")
        for n in c["nodes"]:
            if n["embedding_text"] not in vectors or n["id"] not in documents["mentions.json"]:
                raise ValueError("incomplete_turn_cache")
    splits = {c["id"]: c["split"] for c in conversations}
    for q in queries:
        if q["query"] not in vectors or q["split"] != splits[q["conversation"]]:
            raise ValueError("invalid_query_split_or_vector")
    labels = documents["labels.json"]
    if set(labels) != {q["id"] for q in queries}:
        raise ValueError("invalid_label_keys")
    for q in queries:
        node_ids = {n["id"] for c in conversations if c["id"] == q["conversation"] for n in c["nodes"]}
        if not labels[q["id"]]["evidence"] or not set(labels[q["id"]]["evidence"]) <= node_ids:
            raise ValueError("invalid_label_evidence")
    # Labels leave this loader via a separate return value; no engine receives them.
    return CachedData(conversations, queries, documents["mentions.json"], documents["full-graphs.json"],
                      vectors, hashes), labels


def anchored_entities(node, mentions, speakers):
    ignored = PRONOUNS | {normalize_name(s) for s in speakers}
    entities = set()
    for mention in mentions[node["id"]]:
        if mention.get("ignored"):
            continue
        start, end, quote = mention["start"], mention["end"], mention["quote"]
        if (not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start
                or node["text"][start:end] != quote):
            raise ValueError("unverified_cached_mention")
        name = normalize_name(quote)
        if name and name not in ignored:
            entities.add(name)
    return frozenset(entities)


def objective(node):
    return (node.get("role", "user") == "user" and "?" not in node["text"]
            and UNCERTAIN.search(node["text"]) is None)


def turn_times(nodes):
    """Day units, original chronological session order, unique intra-session turn timestamps."""
    dates = [datetime.strptime(n["date"], "%I:%M %p on %d %B, %Y") for n in nodes]
    origin = min(dates)
    result = {n["id"]: (date - origin).total_seconds() / 86400 + i * 1e-8
              for i, (n, date) in enumerate(zip(nodes, dates, strict=True))}
    values = list(result.values())
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("cached_turn_order_is_not_chronological")
    return result


class ConversationMemory:
    """No label argument, no query-dependent prerequisite for evidence capture.

    All anchored historical pairs are considered. No per-entity Top-N/most-recent
    representative is selected: removing a source must not generate replacement events.
    """

    def __init__(self, conversation, mentions, graph, vectors, method, k, config):
        self.conversation, self.method, self.k, self.config = conversation, method, k, config
        self.nodes = {n["id"]: n for n in conversation["nodes"]}
        self.order = {n["id"]: i for i, n in enumerate(conversation["nodes"])}
        self.times = turn_times(conversation["nodes"])
        self.entities = {i: anchored_entities(n, mentions, conversation["speakers"]) for i, n in self.nodes.items()}
        self.vectors = vectors
        self.struct = {(e["src"], e["dst"]): float(e["weight"]) for e in graph}
        if any(a not in self.nodes or b not in self.nodes or a == b for a, b in self.struct):
            raise ValueError("invalid_cached_graph")
        self.active, self.deleted = set(), set()
        self.index = defaultdict(set)
        self.ledger = PlasticityLedger()
        self.events = []
        self.edge_keys = set()
        self.ungated = {}
        self.naive, self.naive_time = None, None
        self.trace = EligibilityBuffer(window=5)
        self.base_cache = {}
        self.timings = []
        self.documents = {i: Counter(tokenize(n["embedding_text"])) for i, n in self.nodes.items()}
        self.eligible_sources = []

    def ingest(self, node):
        sid, now = node["id"], self.times[node["id"]]
        if sid in self.deleted:
            return
        anchors = self.entities[sid]
        if objective(node):
            self.eligible_sources.append(sid)
            if self.method.startswith("ours_"):
                matched = sorted(set().union(*(self.index[e] for e in sorted(anchors)))) if anchors else []
                self.trace.record({i: 1.0 for i in matched}, now)
                for a, b in itertools.combinations(matched, 2):
                    # Distinct historical turns; both precede the bridge's session.
                    if node["session"] in {self.nodes[a]["session"], self.nodes[b]["session"]}:
                        continue
                    gate = compute_evidence_gate(node.get("role", "user"), {a}, {b}, sid,
                                                 has_structural_edge=(a, b) in self.struct or (b, a) in self.struct)
                    if gate:
                        for src, dst in ((a, b), (b, a)):
                            event = PlasticityEvent(f"{self.order[sid]:06d}|{src}|{dst}", src, dst,
                                                    now, 1, gate, (src, dst, sid))
                            self.events.append(event)
                            self.edge_keys.add((src, dst))
                            self.ledger.append(event)
            for anchor in sorted(anchors):
                self.index[anchor].add(sid)
        self.active.add(sid)

    def ingest_all(self, excluded=frozenset()):
        self.deleted.update(excluded)
        for node in self.conversation["nodes"]:
            self.ingest(node)

    def weights(self, now):
        if self.method == "ungated_hebbian":
            items = self.ungated.items()
        elif self.naive is not None:
            items = ((e, decay_weight(w, now - self.naive_time, self.ledger.params.tau_decay))
                     for e, w in self.naive.items())
        else:
            items = ((e, self.ledger.weight(*e, now)) for e in sorted(self.edge_keys))
        return {e: float(w) for e, w in items if w > 0 and all(i in self.active for i in e)}

    def effective_edges(self, now):
        weights = {e: w for e, w in self.struct.items() if all(i in self.active for i in e)}
        for e, w in self.weights(now).items():
            weights[e] = min(1.0, weights.get(e, 0.0) + w)
        return [dict(src=a, dst=b, weight=w, relation="ROUTING") for (a, b), w in sorted(weights.items())]

    def base(self, text):
        key = (tuple(sorted(self.active)), text)
        if key not in self.base_cache:
            ids = sorted(self.active)
            # Per-vector dot keeps arithmetic independent of candidate matrix size after deletion.
            dense = {i: float(np.dot(self.vectors[self.nodes[i]["embedding_text"]], self.vectors[text])) for i in ids}
            lexical = bm25(tokenize(text), {i: self.documents[i] for i in ids})
            dense_ids, lex_ids = ranked(dense, 50), ranked(lexical, 50)
            candidates, _ = fuse(dense_ids, lex_ids)
            seed, _ = calibrate_seeds(candidates, [SimpleNamespace(id="full", text=text, weight=1)],
                                      {"full": {i: dense[i] for i in dense_ids}}, {"full": lexical})
            self.base_cache[key] = (candidates, seed)
        return self.base_cache[key]

    def retrieve(self, text, now, learn=False):
        start = perf_counter()
        candidates, seed = self.base(text)
        graph = bounded_graph(candidates, seed, self.effective_edges(now), depth=self.config["depth"],
                              node_cap=self.config["node_cap"], edge_cap=self.config["edge_cap"],
                              fanout=self.config["fanout"])
        output = spread(graph, seed, kernel="row" if self.method == "ours_row_kernel" else "floor", mode="restart")
        selected = study_readout(candidates, output["scores"], self.k)
        if learn:
            self.trace.record({i: output["scores"].get(i, 0) for i in selected}, now)
            if self.method == "ungated_hebbian":
                pairs = set(itertools.permutations(selected, 2))
                for edge in sorted(self.ungated.keys() | pairs):
                    self.ungated[edge] = ungated_hebbian_step(self.ungated.get(edge, 0), edge in pairs)
        self.timings.append(dict(operation="retrieval", seconds=perf_counter() - start))
        return dict(selected=selected, candidates=len(candidates), local_nodes=len(graph["node_ids"]),
                    local_edges=len(graph["edges"]), truncated=graph["truncated_reasons"],
                    iterations=output["iterations"])

    def retract(self, source, now):
        self.deleted.add(source)
        self.active.discard(source)
        for members in self.index.values():
            members.discard(source)
        start = perf_counter()
        if self.method == "ours_naive_unlearn":
            self.naive = self.ledger.naive_subtract_weights(self.deleted, now)
            self.naive_time = now
            stats = dict(inspected_events=self.ledger.total_events, total_events=self.ledger.total_events)
        else:
            stats = self.ledger.retract_source(source)
        seconds = perf_counter() - start
        # The timer isolates weight retraction, not candidate/visibility maintenance or full oracle reruns.
        self.ungated = {e: w for e, w in self.ungated.items() if source not in e}
        return dict(**stats, inspected_ratio=stats["inspected_events"] / max(1, stats["total_events"])), seconds


def choose_noise(conversation_id, conversations, count=4):
    # Other DEV conversations only; no official question vector or label access.
    pool = [n for c in conversations if c["split"] == "dev" and c["id"] != conversation_id for n in c["nodes"]]
    ordered = sorted(pool, key=lambda n: hashlib.sha256((conversation_id + "/" + n["id"]).encode()).hexdigest())
    if len(ordered) < count:
        raise ValueError("insufficient_independent_dev_noise_vectors")
    return [dict(source=n["id"], text=n["embedding_text"]) for n in ordered[:count]]


def choose_deletions(memory, count=3, noisy_memory=None):
    bridge_counts = Counter()
    for event in memory.events:
        bridge_counts.update(set(event.evidence_sources) - {event.src, event.dst})
    selected = sorted(bridge_counts, key=lambda s: (-bridge_counts[s], s))[:count]
    endpoints = Counter(i for event in memory.events for i in (event.src, event.dst))
    if noisy_memory is not None:
        for edge in noisy_memory.ungated:
            endpoints.update(edge)
    for source in sorted(endpoints, key=lambda s: (-endpoints[s], s)):
        if len(selected) >= count:
            break
        if source not in selected:
            selected.append(source)
    return selected


def compare_weights(memory, oracle, now):
    left, right = memory.weights(now), oracle.weights(now)
    edges = sorted(left.keys() | right.keys())
    a = np.array([left.get(e, 0.0) for e in edges], dtype=np.float64)
    b = np.array([right.get(e, 0.0) for e in edges], dtype=np.float64)
    return dict(max_weight_error=float(np.max(np.abs(a - b), initial=0)),
                bitwise_equal=a.tobytes() == b.tobytes(), active_equal=memory.active == oracle.active,
                actual_nonzero_edges=len(left), oracle_nonzero_edges=len(right))


def drift(memory, support, now):
    weights = memory.weights(now)
    associative = {e: w for e, w in weights.items() if e not in memory.struct}
    unsupported = {e: w for e, w in associative.items() if e not in support}
    return dict(parasitic_edge_count=len(unsupported), nonstructural_edges=len(associative),
                parasitic_edge_rate=len(unsupported) / len(associative) if associative else 0.0,
                parasitic_max_weight=max(unsupported.values(), default=0.0))

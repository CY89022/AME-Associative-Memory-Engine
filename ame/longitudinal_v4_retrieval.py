"""V4 paired hybrid retrieval. The ranker has no label argument."""

import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ame.algorithms import bm25, fuse, ranked
from ame.locomo_plasticity import anchored_entities, load_cache, objective, turn_times
from ame.longitudinal_runtime import VisibleEvent, extract, seed_distribution
from ame.longitudinal_v4_state import LayeredAbelianState, rng_for

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "results/longitudinal-eval-v2-cloud/inputs.json"
LOCO = ROOT / "results/retrieval-study-v1-20261119-r6"
K = 4
ALPHAS = (0.40, 0.65, 0.85)
CELLS = ("NF", "NC", "GF", "GC")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def words(text, mask):
    if mask:
        text = re.sub(r"\d+", "0", text)
    return re.findall(r"\w+", text.casefold())


@dataclass(frozen=True)
class Probe:
    qid: str
    text: str
    vector: np.ndarray
    gold: tuple
    anchor: str = ""


def edge_add(edges, i, j, weight):
    if i != j:
        edges[i, j] = edges[j, i] = max(weight, edges.get((i, j), 0))


class Index:
    def __init__(self, documents, edges, chains=None):
        self.ids = sorted(documents)
        self.pos = {sid: j for j, sid in enumerate(self.ids)}
        self.vectors = np.array([documents[s][1] for s in self.ids])
        self.docs = {
            mask: {s: Counter(words(documents[s][0], mask)) for s in self.ids} for mask in (False, True)
        }
        self.chains = chains
        self.links = defaultdict(dict)
        for (a, b), w in sorted(edges.items()):
            self.links[a][b] = w
        self.norm = {a: max(1, sum(adj.values())) for a, adj in self.links.items()}
        self.src = np.array([self.pos[i] for i, _ in edges], dtype=int)
        self.dst = np.array([self.pos[j] for _, j in edges], dtype=int)
        self.mass = np.array([w / self.norm[i] for (i, _), w in edges.items()])

    def seeds(self, text, vector, mask):
        dense = dict(zip(self.ids, (self.vectors @ vector).tolist(), strict=True))
        lex = bm25(words(text, mask), self.docs[mask])
        base, fused = fuse(ranked(dense, 50), ranked(lex, 50))
        seed = seed_distribution(
            self.ids, base, fused, dense, lex, {"seed_strategy": "sharpened_top3", "seed_budget": 3}
        )
        already = set(base)
        return seed, base + [i for i in ranked(dense, len(dense)) if i not in already]

    def lookup(self, seed, alpha):
        lookup = (1 - alpha) * seed
        for j in np.flatnonzero(seed):
            x = self.ids[j]
            for dest, value in self.links.get(x, {}).items():
                lookup[self.pos[dest]] += alpha * seed[j] * value / self.norm[x]
        return lookup

    def score(self, seed, alpha):
        lookup = self.lookup(seed, alpha)
        first = (1 - alpha) * seed
        current = seed
        for step in range(1, 1001):
            moved = np.bincount(self.dst, weights=current[self.src] * self.mass, minlength=len(seed))
            following = first + alpha * moved
            if np.abs(following - current).sum() < 1e-12:
                return lookup, following
            current = following
        raise ArithmeticError("restart did not converge")

    def path(self, scores, top):
        if self.chains is not None:
            # Only two-hop, text-bound paths; a repeated source cannot occupy two slots.
            return list(
                min(
                    self.chains,
                    key=lambda path: (
                        -round((1 + self.chains[path]) * sum(scores[s] for s in path), 14),
                        path,
                    ),
                )
            )
        # On turn graphs no predicate labels exist. Use a shortest connected witness, not entailment.
        adj = self.links.get(top, {})
        best = {d: (scores[d] * w, (top, d)) for d, w in adj.items()}
        for mid, w in adj.items():
            for d, w2 in self.links.get(mid, {}).items():
                if d == top or d in adj:
                    continue
                quality = scores[d] * w * w2
                if d not in best or quality > best[d][0]:
                    best[d] = (quality, (top, mid, d))
        return list(min(best.values(), key=lambda t: (-t[0], t[1]))[1]) if best else [top]

    def read(self, seed, base, alpha):
        result = {}
        for tag, vec in zip(("N", "G"), self.score(seed, alpha), strict=True):
            scores = dict(zip(self.ids, vec.tolist(), strict=True))
            rank = {sid: j for j, sid in enumerate(base)}
            ids = sorted(self.ids, key=lambda x: (-round(scores[x], 14), rank[x], x))
            result[tag + "F"] = ids[:K]
            result[tag + "C"] = list(dict.fromkeys(self.path(scores, ids[0]) + ids))[:K]
        return result


def cloud_data():
    data = json.loads(CLOUD.read_bytes())
    bank = {k: np.asarray(v) for k, v in data["vector_bank"].items()}
    matrix = np.array(list(bank.values()))
    if matrix.shape != (4480, 1024) or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6):
        raise ValueError("unexpected V2 cache")
    return data["stories"], bank


def controlled(group, fanout, bank):
    public, probes, ledger = {}, [], LayeredAbelianState()
    observed, required, reports = {}, {}, []
    entities = defaultdict(list)

    def put(text, key, terms):
        sid = digest(key)[:24]
        if sid in public:
            raise ValueError("collision")
        public[sid] = text, bank[digest(text)]
        for term in terms:
            entities[term].append(sid)
        return sid

    for story in group:
        key = story["id"]
        r = rng_for(f"corpus/{key}/{fanout}")
        turns = [VisibleEvent(**x) for x in story["stream"]]
        parsed = []
        for t in turns:
            facts, directive = extract(t)
            if facts and not directive:
                parsed.extend(facts)
        obs = [f for f in parsed if f.predicate == "observed"]
        station = obs[0].subject
        for f in parsed:
            if f.predicate in ("observed", "requires", "advertises"):
                sid = put(f.text, f.id, f.entities)
                if f.predicate == "observed":
                    observed[f.subject] = sid
                if f.predicate == "requires":
                    required[f.subject] = sid
        by_station = defaultdict(list)
        for f in parsed:
            if f.predicate == "uses" and f.polarity == 1:
                by_station[f.subject].append(f)
        primary = by_station[station]
        first, second = primary[0], primary[-1]
        assert first.object != second.object
        batch = [first, second] + [first if r.random() < 0.60 else second for _ in range(fanout - 2)]
        accepted = []
        for sub, batch0 in by_station.items():
            for j, f in enumerate(batch if sub == station else batch0):
                sid = put(f.text, f"{key}/{sub}/{j}", f.entities)
                ledger.add(sid, (sub, f.object), j, 1.0)
                reports.append((sub, f.object, sid))
                if sub == station and f.object == first.object:
                    accepted.append(sid)
        prior = sorted({t.text for t in turns if t.kind == "query" and t.text.startswith("Could ")})
        for j, text in enumerate(prior):
            put(text, f"{key}/archive/{j}", sorted(set(words(text, False)) & set(entities)))
        query = next(t.text for t in turns if t.kind == "query" and t.text.startswith("Which original"))
        anchor = observed[station]
        probes.append(
            Probe(
                key,
                query,
                bank[digest(query)],
                ((anchor,), tuple(accepted), (required[first.object],)),
                anchor,
            )
        )
    edges, paths = {}, {}
    for members in entities.values():
        for a, b in itertools.combinations(sorted(set(members)), 2):
            edge_add(edges, a, b, 0.55)
    for sub, proto, sid in reports:
        weight = ledger.weight((sub, proto), fanout)
        a, b = observed[sub], required[proto]
        edge_add(edges, a, sid, 0.55 + 0.45 * weight)
        paths[a, sid, b] = weight
    for query in probes:
        if len({b for a, _, b in paths if a == query.anchor}) < 2:
            raise AssertionError("no competition")
    return Index(public, edges, paths), probes


def conversation(data, labels, c):
    cid = c["id"]
    times = turn_times(c["nodes"])
    memory, index, nodes = LayeredAbelianState(), defaultdict(set), {}
    edges = {(e["src"], e["dst"]): e["weight"] for e in data.graphs[cid]}
    sessions = {n["id"]: n["session"] for n in c["nodes"]}
    for t in c["nodes"]:
        sid, text = t["id"], t["embedding_text"]
        nodes[sid] = text, data.vectors[text]
        if not objective(t):
            continue
        names = sorted(anchored_entities(t, data.mentions, c["speakers"]))
        matches = sorted({x for name in names for x in index[name]})
        for a, b in itertools.combinations(matches, 2):
            if t["session"] in {sessions[a], sessions[b]} or (a, b) in edges or (b, a) in edges:
                continue
            memory.add((sid, a, b), (a, b), times[sid], 1.0)
        for name in names:
            index[name].add(sid)
    now = max(times.values()) + 1e-6
    for pair in memory.sums:
        edge_add(edges, *pair, memory.weight(pair, now))
    corpus = Index(nodes, edges)
    questions = [
        Probe(q["id"], q["query"], data.vectors[q["query"]], tuple((s,) for s in labels[q["id"]]["evidence"]))
        for q in data.queries
        if q["conversation"] == cid
    ]
    return corpus, questions


def evaluate(index, query, alpha, mask, seed, base, cluster, fanout):
    predictions = index.read(seed, base, alpha)
    relevant = set(itertools.chain.from_iterable(query.gold))
    row = dict(
        cluster=cluster,
        query=query.qid,
        masked=mask,
        fanout=fanout,
        alpha=alpha,
        gold=query.gold,
        seeds=base[:3],
        anchor=query.anchor,
        anchor_rank=base.index(query.anchor) + 1 if query.anchor else None,
        candidates=len(index.ids),
        selected=predictions,
        hits={},
        outside={},
    )
    for key, ids in predictions.items():
        if len(set(ids)) != K:
            raise AssertionError("wrong budget")
        row["hits"][key] = int(all(set(ids).intersection(slot) for slot in query.gold))
        row["outside"][key] = len(set(ids) - relevant) / K
    return row


def retrieve(split, data, labels, stories, bank, choices=None):
    pool = [s for s in stories if s["split"] == split]
    rows = {"controlled": [], "locomo": []}

    def emit(kind, cluster, fanout, index, queries, masks):
        alphas = ALPHAS if choices is None else sorted({0.65, *choices[kind].values()})
        for q in queries:
            for mask in masks:
                seed, base = index.seeds(q.text, q.vector, mask)
                for alpha in alphas:
                    rows[kind].append(evaluate(index, q, alpha, mask, seed, base, cluster, fanout))

    for j in range(0, len(pool), 5):
        for count in (5, 11):
            idx, queries = controlled(pool[j : j + 5], count, bank)
            emit("controlled", f"{split}/{j // 5}", count, idx, queries, (False, True))
    for c in data.conversations:
        if c["split"] == split:
            idx, queries = conversation(data, labels, c)
            emit("locomo", c["id"], 0, idx, queries, (False,))
    return rows


def cached():
    stories, bank = cloud_data()
    data, labels = load_cache(LOCO)
    return data, labels, stories, bank

"""V4 write states and finite-window counterfactual rediscovery. No providers."""

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from ame.plasticity import PlasticityEvent, PlasticityLedger, PlasticityParams

SEED = 2026121604
STATES = ("DiscreteWindow", "HebbianDualTrack", "LayeredAbelianState")
SCALES = (14, 30, 60)


def rng_for(key):
    return random.Random(int.from_bytes(hashlib.sha256(f"{SEED}/{key}".encode()).digest()))


class Revisions:
    def __init__(self):
        self.stack = {}

    def override(self, source, target):
        self.stack[source] = target

    def undo(self, source):
        del self.stack[source]

    def current(self):
        return next(reversed(self.stack.values()), None)


class LayeredAbelianState(Revisions):
    """Soft sums at per-edge reference times. A known event has one atomic contribution."""

    def __init__(self, tau=30, scale=4):
        super().__init__()
        self.tau, self.scale = tau, scale
        self.sums, self.index = {}, {}

    def add(self, source, edge, day, value):
        if source in self.index:
            raise ValueError("duplicate atomic contribution")
        self.sums[edge] = (self.inner(edge, day) + value, day)
        self.index[source] = edge, day, value

    def inner(self, edge, now):
        x, day = self.sums.get(edge, (0.0, now))
        if day > now:
            raise ValueError("nonmonotone time")
        return x * math.exp((day - now) / self.tau)

    def remove(self, source, now):
        edge, day, value = self.index[source]
        new = self.inner(edge, now) - value * math.exp((day - now) / self.tau)
        del self.index[source]
        self.sums[edge] = new, now
        return 1

    def weight(self, edge, now):
        return min(1.0, max(0.0, self.inner(edge, now) / self.scale))


class DiscreteWindow(Revisions):
    def __init__(self, tau):
        super().__init__()
        self.tau, self.history, self.index = tau, defaultdict(dict), {}
        self.cache = {}

    def add(self, source, edge, day, value):
        self.history[edge][source] = (day, value)
        self.index[source] = edge
        self.cache.pop(edge, None)

    def recompute(self, edge, now):
        c = 0
        for day, value in self.history.get(edge, {}).values():
            if now - day <= self.tau:
                c = min(5, max(0, c + (1 if value > 0 else -1)))
        return c / 5

    def weight(self, edge, now):
        if edge in self.cache and self.cache[edge][0] == now:
            return self.cache[edge][1]
        return self.recompute(edge, now)

    def remove(self, source, now):
        edge = self.index.pop(source)
        del self.history[edge][source]
        self.cache[edge] = (now, self.recompute(edge, now))
        return len(self.history[edge])


class HebbianDualTrack(Revisions):
    def __init__(self, tau):
        super().__init__()
        self.book = PlasticityLedger(PlasticityParams(tau_decay=tau))

    def add(self, source, edge, day, value):
        self.book.append(
            PlasticityEvent(source, "subject", str(edge), day, 1 if value > 0 else -1, abs(value), (source,))
        )

    def remove(self, source, now):
        return self.book.retract_source(source)["inspected_events"]

    def weight(self, edge, now):
        return self.book.weight("subject", str(edge), now)


FACTORIES = dict(zip(STATES, (DiscreteWindow, HebbianDualTrack, LayeredAbelianState), strict=True))


def state_trial(split, i):
    r = rng_for(f"conflict/{split}/{i}")
    a, b, c, _ = r.sample(range(4), 4)
    q = r.choice([0.15, 0.30, 0.45])
    log, day, boundary = [], 0, 0
    for target, length in [(a, r.randint(6, 15)), (b, r.randint(3, 9)), (b, r.randint(2, 6))]:
        for _ in range(length):
            day += r.randint(1, 7)
            edge = target if r.random() > q else r.choice([k for k in range(4) if k != target])
            sign = -1 if r.random() < 0.12 else 1
            log.append((str(len(log)), edge, day, sign * r.choice([1, 1, 0.35])))
        if target == a:
            # Explicitly ensure the later veto target and its replacement both have history.
            for e in (a, b):
                day += 1
                log.append((str(len(log)), e, day, 0.35))
        elif not boundary:
            boundary = len(log)
    return log, boundary, b, a, c, q


def choice(state, now):
    mask = state.current()
    return mask if mask is not None else max(range(4), key=lambda i: state.weight(i, now))


def conflict(split, i, method, tau):
    log, j, target, alt, nested, noise = state_trial(split, i)
    s, oracle = FACTORIES[method](tau), FACTORIES[method](tau)
    for event in log[:j]:
        s.add(*event)
    t = log[j - 1][2]
    pre = choice(s, t)
    s.override("h1", alt)
    overlap = s.weight(alt, t) > 0
    conflict_positive = s.weight(target, t) > 0
    stale = int(choice(s, t) == target)
    fixed = [choice(s, t) == alt]
    for event in log[j:]:
        s.add(*event)
    for event in log:
        oracle.add(*event)
    end = log[-1][2] + 2
    fixed.append(choice(s, end) == alt)
    stale += int(choice(s, end) == target)
    s.override("h2", nested)
    fixed.append(choice(s, end) == nested)
    s.undo("h2")
    fixed.append(choice(s, end) == alt)
    s.undo("h1")
    equal = all(s.weight(k, end).hex() == oracle.weight(k, end).hex() for k in range(4))
    return dict(
        cluster=str(i),
        method=method,
        tau=tau,
        noise=noise,
        pre=int(pre == target),
        target=target,
        prior_prediction=pre,
        mask=alt,
        nested=nested,
        mask_ok=sum(fixed),
        stale=stale,
        conflict_positive=conflict_positive,
        overlap=overlap,
        restored=equal and choice(s, end) == choice(oracle, end),
        prediction=choice(s, end),
        recovery=int(choice(s, end) == target),
    )


def high_frequency(n, rep):
    r = rng_for(f"latency/{n}/{rep}")
    events = [(str(j), 0, j * 30 / n, r.choice([1.0, 0.35, -0.35, -1.0])) for j in range(n)]
    removed = r.randrange(n)
    methods = list(STATES)
    if rep % 2:
        methods.reverse()
    for name in methods:
        s = FACTORIES[name](30)
        for ev in events:
            s.add(*ev)
        start = perf_counter_ns()
        scanned = s.remove(str(removed), 30.0)
        measured = s.weight(0, 30.0)
        elapsed = perf_counter_ns() - start
        live = events[:removed] + events[removed + 1 :]
        if name == STATES[2]:
            actual = s.inner(0, 30.0)
            ref = math.fsum(v * math.exp((t - 30) / 30) for _, _, t, v in live)
            expected = max(0.0, min(1.0, ref / 4))
        else:
            rebuilt = FACTORIES[name](30)
            for ev in live:
                rebuilt.add(*ev)
            actual = measured
            ref = expected = rebuilt.weight(0, 30.0)
        yield (
            dict(
                n=n,
                rep=rep,
                method=name,
                scanned=scanned,
                removed=removed,
                error=abs(actual - ref),
                weight_error=abs(measured - expected),
                exact=actual.hex() == ref.hex(),
                within=abs(actual - ref) <= 1e-12,
            ),
            elapsed,
        )


@dataclass(frozen=True)
class Record:
    alias: int
    declaration: bool
    entity: int
    confidence: int
    destination: int


WINDOW = 32


def units(i, record, end):
    # Quantize once at a fixed horizon, then sum integers without accumulated rounding.
    return round((record.confidence / 10) * math.exp((i - end) / 128) * 2**48)


def apply(bindings, sums, rows, i, winner):
    old = bindings.pop(i, None)
    for src, sign in ((old, -1), (winner, 1)):
        if src is not None:
            edge = (rows[src].entity, rows[i].destination)
            v = sums.get(edge, 0) + sign * units(i, rows[i], len(rows))
            if v:
                sums[edge] = v
            else:
                sums.pop(edge, None)
    if winner is not None:
        bindings[i] = winner


def ranking(sums):
    return sorted(sums, key=lambda k: (-min(1.0, sums[k] / (4 * 2**48)), k))[:4]


def discover(rows, excluded=frozenset()):
    """Genesis: scan prior positions, never reuse earlier discovery choices."""
    bindings, sums, reverse = {}, {}, defaultdict(set)
    checks = 0
    for i, rec in enumerate(rows):
        if rec.declaration or i in excluded:
            continue
        candidates = []
        for j in range(max(0, i - WINDOW), i):
            checks += 1
            if j not in excluded and rows[j].declaration and rows[j].alias == rec.alias:
                reverse[j].add(i)
                candidates.append(j)
        if candidates:
            winner = max(candidates, key=lambda j: (rows[j].confidence, j))
            bindings[i] = winner
            key = (rows[winner].entity, rec.destination)
            sums[key] = sums.get(key, 0) + units(i, rec, len(rows))
    return bindings, sums, reverse, checks


def rediscover(rows, bindings, sums, reverse, removed, filtering=False):
    positions, checks = set(), 0
    for i in sorted(reverse[removed]):
        if bindings.get(i) != removed:
            continue
        best = None
        if not filtering:
            positions.add(i)
            for j in range(i - 1, max(-1, i - WINDOW - 1), -1):
                if j == removed:
                    continue
                checks += 1
                positions.add(j)
                if rows[j].declaration and rows[j].alias == rows[i].alias:
                    if best is None or rows[j].confidence > rows[best].confidence:
                        best = j
        apply(bindings, sums, rows, i, best)
    return len(positions), checks


def ambiguity(i):
    r = rng_for(f"ambiguity/{i}")
    rows = [
        Record(r.randrange(4), r.random() < 0.36, r.randrange(16), r.randint(1, 10), r.randrange(8))
        for _ in range(512)
    ]
    orig, state, reverse, _ = discover(rows)
    removed = max(reverse, key=lambda x: (sum(orig.get(j) == x for j in reverse[x]), -x))
    oracle, correct, _, cost = discover(rows, {removed})
    result = dict(
        cluster=i,
        removed=removed,
        full_checks=cost,
        index_entries=sum(map(len, reverse.values())),
        affected=len(reverse[removed]),
        changed=sum(orig[j] != oracle.get(j) for j in orig),
        fallback=sum(orig[j] == removed and j in oracle for j in orig),
    )
    for name in ("filter", "local"):
        b, v = orig.copy(), state.copy()
        size, checks = rediscover(rows, b, v, reverse, removed, name == "filter")
        result[name] = dict(
            positions=size,
            checks=checks,
            bindings=b == oracle,
            totals=v == correct,
            top4=ranking(v) == ranking(correct),
            error=max(abs(v.get(k, 0) - correct.get(k, 0)) for k in v.keys() | correct.keys()) / 2**48,
        )
    return result


def timing_summary(rows, durations):
    out = []
    for n in (100, 300, 1000):
        for m in STATES:
            ids = [i for i, r in enumerate(rows) if r["n"] == n and r["method"] == m]
            us = np.array([durations[j] for j in ids]) / 1000
            out.append(dict(n=n, method=m, p50=float(np.median(us)), p95=float(np.quantile(us, 0.95))))
    return out

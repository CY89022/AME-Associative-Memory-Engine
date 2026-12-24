"""Evidence-gated associative plasticity and localized causal replay.

Pure deterministic state and math primitives for plastic routing over immutable facts.
"""

import math
from dataclasses import dataclass

import numpy as np


def _finite(value: float, name: str, lower: float = -math.inf, upper: float = math.inf) -> float:
    val = float(value)
    if not math.isfinite(val) or val < lower or val > upper:
        raise ValueError(f"invalid_{name}")
    return val


@dataclass(frozen=True)
class PlasticityParams:
    eta_pos: float = 0.25
    eta_neg: float = 0.35
    tau_decay: float = 30.0
    w_max: float = 1.0

    def __post_init__(self) -> None:
        _finite(self.eta_pos, "eta_pos", 0.0, 1.0)
        _finite(self.eta_neg, "eta_neg", 0.0, 1.0)
        tau = _finite(self.tau_decay, "tau_decay", 0.0)
        wmax = _finite(self.w_max, "w_max", 0.0, 1.0)
        if tau <= 0.0:
            raise ValueError("invalid_tau_decay")
        if wmax <= 0.0:
            raise ValueError("invalid_w_max")


@dataclass(frozen=True)
class PlasticityEvent:
    event_id: str
    src: str
    dst: str
    timestamp: float
    polarity: int
    gate: float
    evidence_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("invalid_event_id")
        if not isinstance(self.src, str) or not isinstance(self.dst, str) or not self.src or not self.dst:
            raise ValueError("invalid_edge_endpoints")
        if self.src == self.dst:
            raise ValueError("self_loop_not_allowed")
        _finite(self.timestamp, "timestamp")
        if self.polarity not in (-1, 1):
            raise ValueError("invalid_polarity")
        _finite(self.gate, "gate", 0.0, 1.0)
        if not self.evidence_sources or any(not isinstance(s, str) or not s for s in self.evidence_sources):
            raise ValueError("invalid_evidence_sources")
        object.__setattr__(self, "evidence_sources", tuple(sorted(set(self.evidence_sources))))


def decay_weight(weight: float, dt: float, tau_decay: float) -> float:
    """Apply continuous-time exponential decay over elapsed non-negative time dt."""
    w = _finite(weight, "weight", 0.0)
    elapsed = _finite(dt, "dt", 0.0)
    tau = _finite(tau_decay, "tau_decay", 0.0)
    if tau <= 0.0:
        raise ValueError("invalid_tau_decay")
    if w == 0.0 or elapsed == 0.0:
        return w
    return w * math.exp(-elapsed / tau)


def apply_plasticity_step(
    weight: float,
    dt: float,
    polarity: int,
    gate: float,
    params: PlasticityParams = PlasticityParams(),
) -> float:
    """Apply continuous decay followed by bounded gated Hebbian / anti-Hebbian update U_l(w)."""
    w = _finite(weight, "weight", 0.0, params.w_max)
    g = _finite(gate, "gate", 0.0, 1.0)
    if polarity not in (-1, 1):
        raise ValueError("invalid_polarity")
    decayed = decay_weight(w, dt, params.tau_decay)
    if polarity == 1:
        updated = decayed + params.eta_pos * g * (params.w_max - decayed)
        return min(params.w_max, max(0.0, updated))
    return max(0.0, decayed - params.eta_neg * g)


def ungated_hebbian_step(
    weight: float,
    co_retrieved: bool,
    decay_lambda: float = 0.005,
    eta: float = 0.02,
    w_max: float = 1.0,
) -> float:
    """Reference ungated co-retrieval Hebbian step (HeLa-Mem baseline style)."""
    w = _finite(weight, "weight", 0.0, w_max)
    lam = _finite(decay_lambda, "decay_lambda", 0.0, 1.0)
    lr = _finite(eta, "eta", 0.0, 1.0)
    wmax = _finite(w_max, "w_max", 0.0, 1.0)
    if wmax <= 0.0:
        raise ValueError("invalid_w_max")
    updated = (1.0 - lam) * w + (lr if co_retrieved else 0.0)
    return min(wmax, max(0.0, updated))


def replay_edge_events(
    events: list[PlasticityEvent] | tuple[PlasticityEvent, ...],
    eval_time: float | None = None,
    tombstones: set[str] | frozenset[str] = frozenset(),
    params: PlasticityParams = PlasticityParams(),
) -> tuple[float, float | None, int]:
    """Replay surviving events on a single edge from zero; return (weight, last_time, applied_count)."""
    surviving = [ev for ev in events if tombstones.isdisjoint(ev.evidence_sources)]
    if not surviving:
        if eval_time is not None:
            _finite(eval_time, "eval_time")
        return 0.0, None, 0
    ordered = sorted(surviving, key=lambda ev: (ev.timestamp, ev.event_id))
    weight = 0.0
    last_time = ordered[0].timestamp
    for ev in ordered:
        dt = ev.timestamp - last_time
        weight = apply_plasticity_step(weight, dt, ev.polarity, ev.gate, params)
        last_time = ev.timestamp
    if eval_time is not None:
        now = _finite(eval_time, "eval_time")
        if now < last_time:
            raise ValueError("eval_time_before_last_event")
        weight = decay_weight(weight, now - last_time, params.tau_decay)
    return weight, last_time, len(ordered)


def compute_evidence_gate(
    source_role: str,
    endpoint_sources_u: set[str] | tuple[str, ...],
    endpoint_sources_v: set[str] | tuple[str, ...],
    bridge_source_id: str,
    has_structural_edge: bool = False,
    source_trust: float = 1.0,
    verification_score: float = 1.0,
) -> float:
    """Compute objective evidentiary gate g_k; strictly zero for assistant outputs or non-independent sources."""
    trust = _finite(source_trust, "source_trust", 0.0, 1.0)
    verify = _finite(verification_score, "verification_score", 0.0, 1.0)
    if source_role != "user" or has_structural_edge or not bridge_source_id:
        return 0.0
    su, sv = set(endpoint_sources_u), set(endpoint_sources_v)
    if not su or not sv or not su.isdisjoint(sv):
        return 0.0
    if bridge_source_id in su or bridge_source_id in sv:
        return 0.0
    return trust * verify


class EligibilityBuffer:
    """Short-lived eligibility traces from online activation; never mutates persistent edge weights."""

    def __init__(self, window: float = 5.0, min_activation: float = 1e-3) -> None:
        win = _finite(window, "window", 0.0)
        if win <= 0.0:
            raise ValueError("invalid_window")
        self.window = win
        self.min_activation = _finite(min_activation, "min_activation", 0.0)
        self._traces: dict[str, tuple[float, float]] = {}

    def record(self, activations: dict[str, float], timestamp: float) -> None:
        now = _finite(timestamp, "timestamp")
        self.prune(now)
        for node_id, score in activations.items():
            val = _finite(score, "activation_score", 0.0)
            if val >= self.min_activation:
                prev = self._traces.get(node_id)
                if prev is None or now >= prev[0]:
                    self._traces[node_id] = (now, val)

    def prune(self, timestamp: float) -> None:
        now = _finite(timestamp, "timestamp")
        expired = [nid for nid, (t0, _) in self._traces.items() if now - t0 > self.window]
        for nid in expired:
            del self._traces[nid]

    def eligible_nodes(self, timestamp: float) -> dict[str, float]:
        now = _finite(timestamp, "timestamp")
        self.prune(now)
        return {nid: score for nid, (_, score) in self._traces.items()}


class PlasticityLedger:
    """Append-only edge-level plasticity ledger with O(|Delta L|) localized causal replay."""

    def __init__(self, params: PlasticityParams = PlasticityParams()) -> None:
        self.params = params
        self._seen_event_ids: set[str] = set()
        self._edge_events: dict[tuple[str, str], list[PlasticityEvent]] = {}
        self._source_to_edges: dict[str, set[tuple[str, str]]] = {}
        self._edge_state: dict[tuple[str, str], tuple[float, float | None]] = {}
        self._event_deltas: dict[str, tuple[tuple[str, str], float, float]] = {}
        self._tombstones: set[str] = set()

    @property
    def tombstones(self) -> frozenset[str]:
        return frozenset(self._tombstones)

    @property
    def total_events(self) -> int:
        return len(self._seen_event_ids)

    def append(self, event: PlasticityEvent) -> float:
        if event.event_id in self._seen_event_ids:
            raise ValueError("duplicate_event_id")
        edge = (event.src, event.dst)
        history = self._edge_events.get(edge, [])
        if history and (event.timestamp, event.event_id) <= (history[-1].timestamp, history[-1].event_id):
            raise ValueError("out_of_order_event_timestamp")
        self._seen_event_ids.add(event.event_id)
        self._edge_events.setdefault(edge, []).append(event)
        for src_id in event.evidence_sources:
            self._source_to_edges.setdefault(src_id, set()).add(edge)
        if not self._tombstones.isdisjoint(event.evidence_sources):
            curr_w, last_t = self._edge_state.get(edge, (0.0, None))
            self._event_deltas[event.event_id] = (edge, event.timestamp, 0.0)
            return self.weight(event.src, event.dst, event.timestamp) if last_t is not None else curr_w
        prev_w, last_t = self._edge_state.get(edge, (0.0, None))
        decayed_before = 0.0 if last_t is None else decay_weight(
            prev_w, event.timestamp - last_t, self.params.tau_decay
        )
        new_w = apply_plasticity_step(
            prev_w,
            0.0 if last_t is None else event.timestamp - last_t,
            event.polarity,
            event.gate,
            self.params,
        )
        self._edge_state[edge] = (new_w, event.timestamp)
        self._event_deltas[event.event_id] = (edge, event.timestamp, new_w - decayed_before)
        return new_w

    def retract_sources(
        self, source_ids: list[str] | tuple[str, ...] | set[str] | frozenset[str]
    ) -> dict[str, int]:
        """Tombstone one or more sources and causally replay each affected edge at most once."""
        cleaned = {s for s in source_ids if isinstance(s, str) and s}
        if not cleaned or len(cleaned) != len(set(source_ids)):
            raise ValueError("invalid_source_id")
        self._tombstones.update(cleaned)
        affected_set: set[tuple[str, str]] = set()
        for sid in cleaned:
            affected_set.update(self._source_to_edges.get(sid, ()))
        affected = sorted(affected_set)
        replayed_events = 0
        for edge in affected:
            events = self._edge_events[edge]
            replayed_events += len(events)
            w, last_t, count = replay_edge_events(
                events, eval_time=None, tombstones=self._tombstones, params=self.params
            )
            if count == 0:
                self._edge_state.pop(edge, None)
            else:
                self._edge_state[edge] = (w, last_t)
        return {
            "affected_edges": len(affected),
            "inspected_events": replayed_events,
            "total_events": self.total_events,
            "total_edges": len(self._edge_events),
        }

    def retract_source(self, source_id: str) -> dict[str, int]:
        """Tombstone source_id and causally replay only affected edges in O(|Delta L|)."""
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("invalid_source_id")
        return self.retract_sources((source_id,))

    def weight(self, src: str, dst: str, eval_time: float | None = None) -> float:
        state = self._edge_state.get((src, dst))
        if state is None or state[1] is None:
            if eval_time is not None:
                _finite(eval_time, "eval_time")
            return 0.0
        w, last_t = state
        if eval_time is None:
            return w
        now = _finite(eval_time, "eval_time")
        if now < last_t:
            raise ValueError("eval_time_before_last_event")
        return decay_weight(w, now - last_t, self.params.tau_decay)

    def associative_matrix(self, node_ids: list[str] | tuple[str, ...], eval_time: float) -> np.ndarray:
        now = _finite(eval_time, "eval_time")
        index = {nid: idx for idx, nid in enumerate(node_ids)}
        if len(index) != len(node_ids):
            raise ValueError("duplicate_node_ids")
        mat = np.zeros((len(node_ids), len(node_ids)), dtype=np.float64)
        for (src, dst), (w, last_t) in self._edge_state.items():
            if last_t is not None and src in index and dst in index:
                if now < last_t:
                    raise ValueError("eval_time_before_last_event")
                mat[index[src], index[dst]] = decay_weight(w, now - last_t, self.params.tau_decay)
        return mat

    def effective_matrix(
        self,
        node_ids: list[str] | tuple[str, ...],
        eval_time: float,
        struct_weights: np.ndarray | None = None,
        kappa: float = 1.0,
    ) -> np.ndarray:
        scale = _finite(kappa, "kappa", 0.0)
        assoc = self.associative_matrix(node_ids, eval_time)
        if struct_weights is None:
            return np.clip(scale * assoc, 0.0, 1.0)
        base = np.asarray(struct_weights, dtype=np.float64)
        if base.shape != assoc.shape or not np.isfinite(base).all() or (base < 0.0).any():
            raise ValueError("invalid_struct_weights")
        return np.clip(base + scale * assoc, 0.0, 1.0)

    def naive_subtract_weights(
        self,
        retracted_sources: set[str] | frozenset[str],
        eval_time: float,
        decayed_delta: bool = True,
    ) -> dict[tuple[str, str], float]:
        """Baseline demonstrating why in-place delta subtraction fails under clipping/saturation."""
        if self._tombstones:
            raise ValueError("naive_baseline_requires_untombstoned_ledger")
        now = _finite(eval_time, "eval_time")
        result: dict[tuple[str, str], float] = {}
        for edge, events in self._edge_events.items():
            current = self.weight(edge[0], edge[1], now)
            adjustment = 0.0
            for ev in events:
                if not retracted_sources.isdisjoint(ev.evidence_sources):
                    _, t_ev, delta = self._event_deltas[ev.event_id]
                    if now < t_ev:
                        raise ValueError("eval_time_before_last_event")
                    factor = math.exp(-(now - t_ev) / self.params.tau_decay) if decayed_delta else 1.0
                    adjustment += delta * factor
            result[edge] = min(self.params.w_max, max(0.0, current - adjustment))
        return result

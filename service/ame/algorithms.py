"""Pure, deterministic baseline algorithms. No model or database access."""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import jieba
import numpy as np

jieba.setLogLevel(40)
TOKENIZER = jieba.Tokenizer()
SINGLE_VALUE = frozenset({"task_status", "preferred_response_style", "project_database", "current_city"})


def normalize_name(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def tokenize(value):
    return [
        t
        for t in TOKENIZER.lcut_for_search(normalize_name(value), HMM=False)
        if any(ch.isalnum() for ch in t)
    ]


def dictionary_hash():
    return hashlib.sha256((Path(jieba.__file__).parent / "dict.txt").read_bytes()).hexdigest()


def normalize_vector(value, dimensions=None):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 1 or (dimensions is not None and len(x) != dimensions) or not np.isfinite(x).all():
        raise ValueError("invalid_vector")
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("zero_or_invalid_norm")
    return (x / norm).tolist()


def bm25(query_tokens, documents, k1=1.2, b=0.75):
    """documents: mapping ID -> token frequency dictionary. Return positive scores only."""
    n = len(documents)
    if not n or not query_tokens:
        return {}
    lengths = {i: sum(tf.values()) for i, tf in documents.items()}
    avg = sum(lengths.values()) / n
    if avg == 0:
        return {}
    scores = {}
    for term in set(query_tokens):
        df = sum(1 for tf in documents.values() if tf.get(term, 0) > 0)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, tf in documents.items():
            f = tf.get(term, 0)
            if f:
                scores[i] = scores.get(i, 0) + idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lengths[i] / avg))
    return scores


def ranked(scores, limit=50):
    return sorted(scores, key=lambda i: (-scores[i], str(i)))[:limit]


def fuse(dense_ids, lexical_ids, k=60):
    dr = {i: p for p, i in enumerate(dict.fromkeys(dense_ids), 1)}
    lr = {i: p for p, i in enumerate(dict.fromkeys(lexical_ids), 1)}
    scores = {
        i: (1 / (k + dr[i]) if i in dr else 0) + (1 / (k + lr[i]) if i in lr else 0)
        for i in dr.keys() | lr.keys()
    }
    ids = sorted(scores, key=lambda i: (-scores[i], dr.get(i, math.inf), lr.get(i, math.inf), str(i)))
    return ids, scores


def expand_events(ids, facts, limit):
    seeds = ids[: math.ceil(0.75 * limit)]
    selected = list(seeds)
    paths = {}
    budget = limit - math.ceil(0.75 * limit)
    for seed in seeds:
        siblings = sorted(
            (i for i in facts if i not in selected and facts[i]["event_id"] == facts[seed]["event_id"]),
            key=lambda i: (facts[i].get("source_position", 0), str(i)),
        )
        for i in siblings:
            if len(paths) >= budget:
                break
            selected.append(i)
            paths[i] = seed
    for i in ids:
        if len(selected) >= limit:
            break
        if i not in selected:
            selected.append(i)
    return selected[:limit], paths


def validate_span(content, start, end, quote):
    if start >= 0 and end > start and content[start:end] == quote:
        return start, end
    positions = [m.start() for m in re.finditer(f"(?={re.escape(quote)})", content)] if quote else []
    if len(positions) != 1:
        raise ValueError("evidence_span_ambiguous_or_missing")
    return positions[0], positions[0] + len(quote)


def validate_provenance(spans, sources, current_id):
    result = []
    for span in spans:
        source = sources.get(str(span.source_id))
        if not source or source.get("deleted_at") or source.get("text") is None:
            raise ValueError("evidence_source_unavailable")
        content = source["text"]
        start, end = span.start, span.end
        if content[start:end] != span.quote:
            positions = [m.start() for m in re.finditer(f"(?={re.escape(span.quote)})", content)]
            if len(positions) != 1:
                raise ValueError("evidence_span_ambiguous_or_missing")
            start, end = positions[0], positions[0] + len(span.quote)
        if span.role == "SUPPORT" and (
            str(span.source_id) != str(current_id) or source["role"] == "assistant"
        ):
            raise ValueError("invalid_support_role")
        result.append(span.model_copy(update={"start": start, "end": end}))
    if not any(s.role == "SUPPORT" and str(s.source_id) == str(current_id) for s in result):
        raise ValueError("current_support_required")
    return result


def parse_time(expression, reference):
    """Return UTC half-open interval and precision. Unknown never invents a timestamp."""
    if not expression:
        return None, None, "UNKNOWN"
    zone = ZoneInfo("Asia/Shanghai")
    ref = reference.astimezone(zone)
    text = expression.strip()
    if "至" in text or "到" in text or "/" in text:
        parts = re.split(r"至|到|/", text)
        if len(parts) == 2:
            a, _, ap = parse_time(parts[0], reference)
            b, end, bp = parse_time(parts[1], reference)
            upper = end if bp in ("DAY", "WEEK") else b
            if a and upper and a < upper:
                return a, upper, "RANGE"
        return None, None, "UNKNOWN"
    day = ref.replace(hour=0, minute=0, second=0, microsecond=0)
    if text in {"今天", "昨天", "明天"}:
        start = day + timedelta(days={"今天": 0, "昨天": -1, "明天": 1}[text])
        end, precision = start + timedelta(days=1), "DAY"
    elif text in {"本周", "上周", "下周"}:
        start = (
            day - timedelta(days=day.weekday()) + timedelta(weeks={"本周": 0, "上周": -1, "下周": 1}[text])
        )
        end, precision = start + timedelta(days=7), "WEEK"
    else:
        try:
            start = datetime.fromisoformat(text)
            if not start.tzinfo:
                start = start.replace(tzinfo=zone)
            precision = "DAY" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else "INSTANT"
            end = start + timedelta(days=1) if precision == "DAY" else None
        except ValueError:
            return None, None, "UNKNOWN"
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc) if end else None, precision


def overlaps(a, b, c, d):
    return (b is None or c is None or c < b) and (d is None or a is None or a < d)


def canonical(fact):
    obj = fact.object_literal if fact.object_literal is not None else fact.object_entity.name
    return (
        f"主体={fact.subject.name}; 关系={fact.predicate}; 客体={obj}; "
        f"极性={fact.polarity}; 模态={fact.modality}; 说话人={fact.speaker.name}; "
        f"类型={fact.fact_kind}; 时间={fact.time_expression or '未明确'}"
    )


def frequencies(text):
    return dict(Counter(tokenize(text)))

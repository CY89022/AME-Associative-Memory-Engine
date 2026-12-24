"""Conservative query spans, never invented query entities."""

import math
import re
from dataclasses import dataclass

from ame.algorithms import tokenize


@dataclass
class Cue:
    id: str
    kind: str
    text: str
    query_spans: list
    weight: float
    origin: str


def decompose_query(query, entities, corpus, multi=True):
    cues = [Cue("full", "FULL", query, [[0, len(query)]], 1.0, "local")]
    if not multi:
        return cues
    matches = []
    for entity in entities:
        for name in [entity["name"], *entity["aliases"]]:
            if len(name) >= 2 and name != query:
                for m in re.finditer(re.escape(name), query, flags=re.IGNORECASE):
                    matches.append((m.start(), m.end(), str(entity["id"])))
    matches.sort(key=lambda x: (-(x[1] - x[0]), x[0], x[2]))
    spans, seen = [], {query.casefold()}
    for start, end, _ in matches:
        if query[start:end].casefold() in seen or any(start < b and a < end for a, b in spans):
            continue
        spans.append((start, end))
        seen.add(query[start:end].casefold())
        if len(spans) == 3:
            break
    n = len(corpus)
    terms = set(tokenize(query))
    terms = [t for t in terms if len(t) >= 2 and t.casefold() not in seen and t in query]
    df = {t: sum(t in doc for doc in corpus.values()) for t in terms}
    terms.sort(key=lambda t: (-math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)), query.index(t), t))
    for term in terms:
        if len(spans) >= 3:
            break
        start, end = query.index(term), query.index(term) + len(term)
        if any(start < b and a < end for a, b in spans):
            continue
        spans.append((start, end))
    for start, end in spans:
        cues.append(Cue(f"cue{len(cues)}", "SPAN", query[start:end], [[start, end]], 0.5, "local"))
    return cues


def model_cues(query, output):
    if not isinstance(output, dict) or not isinstance(output.get("cues"), list) or len(output["cues"]) > 3:
        raise ValueError("invalid_cues")
    cues = [Cue("full", "FULL", query, [[0, len(query)]], 1.0, "local")]
    seen = {query.casefold()}
    for item in output["cues"]:
        start, end, text = item["start"], item["end"], item["text"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(query):
            raise ValueError("invalid_cue_span")
        if not isinstance(text, str) or query[start:end] != text:
            raise ValueError("invented_cue")
        if text.casefold() not in seen:
            cues.append(Cue(f"cue{len(cues)}", "SPAN", text, [[start, end]], 0.5, "llm"))
            seen.add(text.casefold())
    return cues

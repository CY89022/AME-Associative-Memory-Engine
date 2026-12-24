"""Bounded checks for explicit Chinese first-person purchase questions.

These are rejection guards, not a general parser or a replacement for semantic
verification. Unsupported syntax falls through to independent verification.
No entity aliases or new facts are inferred from surface similarity.
"""

import re

TIME = r"过去|曾经|昨天|今天|前天|去年|今年|上周|本周|从未|从来没有"
QUESTION = re.compile(
    rf"我(?P<time>{TIME})?(?:是否)?在(?P<place>[^，。！？；\n?]{{1,80}}?)"
    r"(?P<verb>购买过|购买了|买过|买了|购买|买)(?P<object>[^，。！？；\n?]{1,80}?)"
    r"(?:了吗|吗)?[？?]?"
)
STATEMENT = re.compile(
    rf"(?:^|[。！？；\n])\s*我(?P<time>{TIME})?(?P<negative>没有|没|不曾)?"
    r"在(?P<place>[^，。！？；\n?]{1,80}?)(?P<verb>购买过|购买了|买过|买了|购买|买)"
    r"(?P<object>[^，。！？；\n?]{1,80})(?=[。！？；\n]|$)"
)
TASK_ACCEPTANCE = re.compile(r"任务(?:本身)?(?:是)?(?:在)?哪里验收")


def check_query_scope(query, items):
    """Check explicit query templates against the already validated fact chain."""
    terminal = items[-1]["fact"]
    if terminal.get("predicate") == "acceptance_location" and TASK_ACCEPTANCE.search(query):
        # These are explicit task relations, not shared mentions. If the chain
        # resolves a task, its required object cannot answer the task's own slot.
        tasks = {
            str(item["fact"]["object_entity_id"])
            for item in items[:-1]
            if item["fact"]["predicate"] == "handoff_task" and item["fact"].get("object_entity_id")
        }
        tasks.update(
            str(item["fact"]["subject_entity_id"])
            for item in items[:-1]
            if item["fact"]["predicate"] == "requires"
        )
        if tasks and str(terminal["subject_entity_id"]) not in tasks:
            raise ValueError("query_target_relation_transfer")
    check_purchase_scope(query, items[-1])


def check_purchase_scope(query, terminal):
    """Reject demonstrated slot mismatches; a return never certifies support."""
    question = QUESTION.fullmatch(query.strip())
    fact = terminal["fact"]
    if not question or fact.get("predicate") != "purchased":
        return
    q = question.groupdict()
    statements = [
        match.groupdict()
        for span in terminal["source_spans"]
        if span.get("role") == "SUPPORT"
        for match in STATEMENT.finditer(span.get("quote", ""))
    ]
    # Unknown syntax is not classified by this deliberately finite grammar.
    if not statements:
        return
    same = [s for s in statements if s["place"] == q["place"] and s["object"] == q["object"]]
    if not same:
        raise ValueError("purchase_query_scope_mismatch")
    if q["time"] in {"昨天", "今天", "前天", "去年", "今年", "上周", "本周"}:
        # Relative dates in different messages do not share a reference date.
        # The verifier must resolve those dates; surface equality is not proof.
        return
    if fact.get("polarity") == "NEGATIVE" and (
        q["time"] in {"过去", "曾经", "从未", "从来没有"} or q["verb"].endswith("过")
    ):
        exhaustive = any(
            s["time"] in {"从未", "从来没有"}
            or (s["time"] is None and s["negative"] and s["verb"].endswith("过"))
            for s in same
        )
        if not exhaustive:
            raise ValueError("negative_scope_not_exhaustive")

"""Evidence selection and deterministic rendering; no graph relation becomes a claim."""

from typing import Literal

from pydantic import Field, StrictBool

from ame.domain import Model
from ame.predicates import REGISTRY


class AnswerSelection(Model):
    answer_status: Literal["SUPPORTED", "INSUFFICIENT"]
    target_subject: str | None = None
    target_predicate: str | None = None
    terminal_fact_id: str | None = None
    supporting_fact_ids: list[str] = Field(default_factory=list, max_length=20)
    relation_chain: list[str] = Field(default_factory=list, max_length=20)


class Verdict(Model):
    index: int = Field(ge=0, strict=True)
    status: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]


class Verification(Model):
    answers_query: StrictBool
    verdicts: list[Verdict] = Field(max_length=20)
    reason_code: (
        Literal[
            "SUPPORTED",
            "QUERY_TARGET_MISMATCH",
            "QUERY_SCOPE_MISMATCH",
            "NEGATIVE_SCOPE_TOO_BROAD",
            "UNSUPPORTED_CLAIM",
            "MISSING_QUALIFIER",
            "INSUFFICIENT_EVIDENCE",
        ]
        | None
    ) = None


def select_claim(selection, evidence, query=None):
    """Target is the terminal entity, never the start entity of a composed query."""
    if selection.answer_status != "SUPPORTED":
        raise ValueError("insufficient")
    chain = selection.relation_chain
    ids = selection.supporting_fact_ids
    if not chain or len(set(chain)) != len(chain) or set(chain) != set(ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid_relation_chain")
    if chain[-1] != selection.terminal_fact_id:
        raise ValueError("terminal_mismatch")
    allowed = {str(e["fact"]["id"]): e for e in evidence}
    if any(i not in allowed for i in chain):
        raise ValueError("unknown_fact_reference")
    items = [allowed[i] for i in chain]
    for item in items:
        fact = item["fact"]
        if item.get("provenance_status") != "VALID" or not item.get("source_spans"):
            raise ValueError("invalid_provenance")
        if (
            item.get("conflict_status") != "CLEAR"
            or fact.get("status") not in ("ACTIVE", "SUPERSEDED")
            or fact.get("unresolved")
        ):
            raise ValueError("fact_not_reliable")
        if fact.get("polarity") not in ("POSITIVE", "NEGATIVE"):
            raise ValueError("missing_polarity")
        if fact.get("modality") == "REPORTED" and not (
            fact.get("speaker_name") or fact.get("speaker_entity_id")
        ):
            raise ValueError("missing_reported_speaker")
    for left, right in zip(items, items[1:]):
        a, b = left["fact"], right["fact"]
        if not a.get("object_entity_id") or str(a["object_entity_id"]) != str(b.get("subject_entity_id")):
            raise ValueError("chain_entity_mismatch")
        if a.get("polarity") != "POSITIVE" or a.get("modality") not in ("ASSERTED", "REPORTED"):
            raise ValueError("chain_not_asserted_relation")
    terminal = items[-1]["fact"]
    if (
        str(terminal.get("subject_entity_id")) != selection.target_subject
        or terminal.get("predicate") != selection.target_predicate
    ):
        raise ValueError("target_slot_mismatch")
    if query is not None:
        from ame.question_scope import check_query_scope

        check_query_scope(query, items)
    rendered = []
    for item in items:
        f = item["fact"]
        contract = REGISTRY.get(f["predicate"])
        subject = f.get("subject_name") or str(f["subject_entity_id"])
        obj = f.get("object_name") if f.get("object_entity_id") else f.get("object_literal")
        if obj is None:
            raise ValueError("missing_object")
        body = (
            contract.template.format(s=subject, o=obj)
            if contract
            else f"{subject}；关系：{f['predicate']}；客体：{obj}"
        )
        qualifiers = []
        if f.get("polarity") == "NEGATIVE":
            qualifiers.append("否定主张")
            # Atomic slots may omit location/event scope. Render the verified
            # support verbatim instead of broadening a scoped negative template.
            quotes = list(
                dict.fromkeys(
                    s["quote"] for s in item["source_spans"] if s.get("role") == "SUPPORT" and s.get("quote")
                )
            )
            if not quotes:
                raise ValueError("negative_support_scope_missing")
            body = "原文限定：" + "；".join("“" + q + "”" for q in quotes)
        if f.get("modality") == "PLANNED":
            qualifiers.append("计划，尚非已发生经历")
        elif f.get("modality") == "REPORTED":
            qualifiers.append("据" + (f.get("speaker_name") or str(f.get("speaker_entity_id"))) + "陈述")
        elif f.get("modality") != "ASSERTED":
            raise ValueError("unsupported_modality")
        if f.get("time_expression"):
            qualifiers.append("时间限定：" + f["time_expression"])
        interval = item.get("valid_time") or {}
        if interval.get("from") or interval.get("to"):
            qualifiers.append(
                f"有效区间[{interval.get('from') or '未知'},{interval.get('to') or '未设结束'})"
            )
        rendered.append(("【" + "；".join(qualifiers) + "】" if qualifiers else "") + body)
    return {
        "text": "；依据：".join(reversed(rendered)) + "。",
        "evidence_ids": ids,
        "selection": selection.model_dump(),
        "relation_steps": [
            {
                "fact_id": str(item["fact"]["id"]),
                "subject_entity_id": str(item["fact"]["subject_entity_id"]),
                "predicate": item["fact"]["predicate"],
                "object_entity_id": str(item["fact"]["object_entity_id"])
                if item["fact"].get("object_entity_id")
                else None,
                "object_literal": item["fact"].get("object_literal"),
                "is_terminal": index == len(items) - 1,
            }
            for index, item in enumerate(items)
        ],
    }

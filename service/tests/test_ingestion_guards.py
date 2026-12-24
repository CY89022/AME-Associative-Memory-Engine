from uuid import uuid4

from ame.domain import ExtractionResult
from ame.ingestion import prepare_facts


def test_purchase_record_noun_cannot_support_purchase_action():
    for text, accepted in (
        ("我的采购记录晨星001号注明供应商是青禾001号。", False),
        ("采购记录注明我买了苹果。", True),
    ):
        source = {"id": uuid4(), "text": text, "role": "user", "deleted_at": None}
        result = ExtractionResult.model_validate(
            {
                "decision": "KEEP",
                "reason_code": "TEST",
                "facts": [
                    {
                        "subject": {"name": "我", "kind": "PERSON"},
                        "predicate": "purchased",
                        "object_literal": "苹果",
                        "source_spans": [
                            {"source_id": str(source["id"]), "start": 0, "end": len(text), "quote": text}
                        ],
                    }
                ],
            }
        )
        facts, rejected = prepare_facts(source, [], result)
        assert bool(facts) is accepted
        assert ("purchase_record_is_not_purchase_action" in rejected) is not accepted

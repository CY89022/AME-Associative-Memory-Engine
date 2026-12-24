import json
from pathlib import Path

import pytest

from ame.answers import AnswerSelection, select_claim
from ame.question_scope import check_purchase_scope


def terminal(quote, polarity="NEGATIVE"):
    return {
        "fact": {"predicate": "purchased", "polarity": polarity},
        "source_spans": [{"role": "SUPPORT", "quote": quote}],
    }


@pytest.mark.parametrize("polarity", ["NEGATIVE", "POSITIVE"])
def test_purchase_location_mismatch_is_not_a_valid_answer(polarity):
    quote = "我没有在城北买苹果。" if polarity == "NEGATIVE" else "我在城北买了苹果。"
    with pytest.raises(ValueError, match="purchase_query_scope_mismatch"):
        check_purchase_scope("我过去在城南买过苹果吗？", terminal(quote, polarity))


@pytest.mark.parametrize(
    "query,quote",
    [
        ("我过去在城南买过苹果吗？", "我没有在城南买苹果。"),
        ("我在城南买过苹果吗？", "我昨天没有在城南买过苹果。"),
        ("我曾经在城南购买过苹果吗？", "我没有在城南购买苹果。"),
    ],
)
def test_single_negative_event_does_not_answer_existential_past(query, quote):
    with pytest.raises(ValueError, match="negative_scope_not_exhaustive"):
        check_purchase_scope(query, terminal(quote))


@pytest.mark.parametrize(
    "query,quote,polarity",
    [
        ("我昨天在城南买苹果了吗？", "我昨天没有在城南买苹果。", "NEGATIVE"),
        ("我过去在城南买过苹果吗？", "我昨天在城南买了苹果。", "POSITIVE"),
        ("我在城南买过苹果吗？", "我从未在城南买苹果。", "NEGATIVE"),
        ("我在城南买过苹果吗？", "我没有在城南买过苹果。", "NEGATIVE"),
    ],
)
def test_positive_and_scope_matching_negative_controls_remain_verifiable(query, quote, polarity):
    check_purchase_scope(query, terminal(quote, polarity))


def test_item_and_role_must_match_same_support_clause():
    evidence = terminal("我没有在城北买苹果。我在城南买了梨。")
    evidence["source_spans"].append({"role": "CONTEXT", "quote": "我在城南买了苹果。"})
    with pytest.raises(ValueError, match="purchase_query_scope_mismatch"):
        check_purchase_scope("我过去在城南买过苹果吗？", evidence)


def test_unsupported_grammar_is_deferred_not_claimed_as_verified():
    check_purchase_scope("Which task requires a tool?", terminal("unknown syntax"))
    check_purchase_scope("我在城南买过苹果吗？", terminal("昨日于城南购得苹果。", "POSITIVE"))


@pytest.mark.parametrize(
    "case",
    json.loads(Path("tests/fixtures/cloud-answer-regressions.json").read_text(encoding="utf-8"))["rows"],
    ids=lambda case: case["query_id"],
)
def test_original_paid_model_responses_preserve_chain_and_reject_negative_scope(case):
    selection = AnswerSelection.model_validate(case["previous_selection"])
    if case["expected_guard_error"]:
        with pytest.raises(ValueError, match=case["expected_guard_error"]):
            select_claim(selection, case["evidence"], case["query"])
    else:
        claim = select_claim(selection, case["evidence"], case["query"])
        assert claim["relation_steps"][-1]["predicate"] == "requires"
        assert "陈述" in claim["text"]


def test_task_location_and_required_object_location_are_distinct_questions():
    from test_acceptance import answer_fixture

    selection, evidence = answer_fixture()
    with pytest.raises(ValueError, match="query_target_relation_transfer"):
        select_claim(selection, evidence, "关联任务本身在哪里验收？")
    assert select_claim(selection, evidence, "任务要求的对象在哪里验收？")
    # A direct task-location fact remains answerable without going through
    # an object's location. The same guard must not reject it.
    selection.relation_chain = selection.supporting_fact_ids = [selection.terminal_fact_id]
    evidence[-1]["fact"].update(
        subject_entity_id=evidence[0]["fact"]["subject_entity_id"], subject_name="任务甲"
    )
    selection.target_subject = evidence[-1]["fact"]["subject_entity_id"]
    assert select_claim(selection, evidence, "关联任务本身在哪里验收？")

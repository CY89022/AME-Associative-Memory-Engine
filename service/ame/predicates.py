"""Finite, versioned contracts. These checks are not semantic truth verification."""

import re
from dataclasses import dataclass

VERSION = "predicates-v1"


@dataclass(frozen=True)
class PredicateContract:
    meaning: str
    subjects: tuple[str, ...]
    object_kinds: tuple[str, ...]
    literal: bool
    fact_kind: str
    single_value: bool
    template: str


ALL = ("PERSON", "ORG", "TASK", "PROJECT", "PLACE", "CONCEPT")
REGISTRY = {
    "purchased": PredicateContract("购买行为", ("PERSON", "ORG"), ALL, True, "EVENT", False, "{s}购买{o}"),
    "has_purchase_record": PredicateContract(
        "持有采购记录", ("PERSON", "ORG"), ("CONCEPT",), True, "STATE", False, "{s}持有采购记录{o}"
    ),
    "has_supplier": PredicateContract(
        "记录的供应商",
        ("CONCEPT", "PROJECT", "TASK"),
        ("ORG", "PERSON", "CONCEPT"),
        True,
        "STATE",
        False,
        "{s}的供应商是{o}",
    ),
    "requires": PredicateContract(
        "执行要求", ("TASK", "PROJECT", "CONCEPT"), ALL, True, "STATE", False, "{s}的执行要求是{o}"
    ),
    "task_status": PredicateContract(
        "任务状态", ("TASK", "CONCEPT", "PERSON"), (), True, "STATE", True, "{s}的任务状态是{o}"
    ),
    "preferred_response_style": PredicateContract(
        "回答偏好", ("PERSON", "ORG", "CONCEPT"), (), True, "STATE", True, "{s}的回答偏好是{o}"
    ),
    "project_database": PredicateContract(
        "数据库选择", ("PERSON", "PROJECT", "CONCEPT"), (), True, "STATE", True, "{s}选择的数据库是{o}"
    ),
    "current_city": PredicateContract(
        "当前城市", ("PERSON", "ORG"), ("PLACE",), True, "STATE", True, "{s}当前所在城市是{o}"
    ),
    "handoff_task": PredicateContract(
        "交接任务", ("ORG", "PERSON", "CONCEPT"), ("TASK",), True, "STATE", False, "{s}的交接任务是{o}"
    ),
    "acceptance_location": PredicateContract(
        "验收地点", ("CONCEPT", "TASK", "PROJECT"), ("PLACE",), True, "STATE", False, "{s}的验收地点是{o}"
    ),
}
ALIASES = {
    "bought": "purchased",
    "supplier": "has_supplier",
    "execution_requirement": "requires",
    "acceptance_place": "acceptance_location",
}
STATES = {x: x for x in ("未开始", "进行中", "已完成", "已取消", "已阻塞", "已暂停")}
STATES.update(
    {
        "完成": "已完成",
        "完成了": "已完成",
        "done": "已完成",
        "completed": "已完成",
        "in_progress": "进行中",
        "cancelled": "已取消",
        "pending": "未开始",
        "blocked": "已阻塞",
    }
)


def validate_contract(fact, support):
    predicate = ALIASES.get(fact.predicate, fact.predicate)
    contract = REGISTRY.get(predicate)
    if contract is None:
        return fact, "UNREGISTERED"
    if fact.subject.kind not in contract.subjects:
        raise ValueError("predicate_subject_type_invalid")
    if fact.object_entity and fact.object_entity.kind not in contract.object_kinds:
        raise ValueError("predicate_object_type_invalid")
    if fact.object_literal is not None and not contract.literal:
        raise ValueError("predicate_literal_not_allowed")
    updates = {"predicate": predicate, "fact_kind": contract.fact_kind}
    if predicate == "task_status":
        value = STATES.get((fact.object_literal or "").strip().casefold())
        if value is None:
            raise ValueError("task_status_not_registered_state")
        updates["object_literal"] = value
    if (
        predicate == "purchased"
        and "采购记录" in support
        and not re.search(
            r"买|购入|购得|购置|购进|购了|购过|采购(?!记录|单|部门|人员|报告|清单)|\b(bought|purchased|buy|ordered)\b",
            support,
            re.I,
        )
    ):
        raise ValueError("purchase_record_is_not_purchase_action")
    return fact.model_copy(update=updates), "CHECKED"

import math
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pytest

from ame.algorithms import (
    bm25,
    expand_events,
    fuse,
    normalize_vector,
    overlaps,
    parse_time,
    tokenize,
    validate_provenance,
)
from ame.domain import Span


def test_vectors():
    assert normalize_vector([3, 4]) == [0.6, 0.8]
    for value in ([0, 0], [float("nan"), 1], [float("inf"), 0]):
        with pytest.raises(ValueError):
            normalize_vector(value)
    for other, score in (([1, 0], 1), ([0, 1], 0), ([-1, 0], -1)):
        assert np.dot(normalize_vector([1, 0]), normalize_vector(other)) == score
    with pytest.raises(ValueError):
        normalize_vector([1, 2], 3)


def test_bm25_hand_calculation():
    docs = {"a": {"苹果": 2, "香蕉": 1}, "b": {"苹果": 1}, "c": {"香蕉": 1, "梨": 1}}
    actual = bm25(["苹果", "苹果"], docs)
    idf = math.log(1 + 1.5 / 2.5)
    assert actual["a"] == pytest.approx(idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2)))
    assert actual["b"] == pytest.approx(idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 2)))
    assert "c" not in actual
    assert bm25([], docs) == {}
    assert bm25(["a"], {}) == {}
    assert bm25(["a"], {"a": {}}) == {}


def test_rrf():
    ids, scores = fuse(["a", "b"], ["a", "c"])
    assert ids == ["a", "b", "c"]
    assert scores["a"] == pytest.approx(2 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert fuse(["a"], [])[1]["a"] == pytest.approx(1 / 61)
    assert fuse(["a", "a"], [])[1]["a"] == pytest.approx(1 / 61)


def test_tokenize():
    assert tokenize("不买苹果 ABC-123 2026-11-16") == ["不", "买", "苹果", "abc", "123", "2026", "11", "16"]


def test_evidence():
    sid = uuid4()
    source = {str(sid): {"text": "我买了苹果", "role": "user"}}
    s = Span(source_id=sid, start=3, end=5, quote="苹果")
    assert validate_provenance([s], source, sid)[0].start == 3
    assert validate_provenance([s.model_copy(update={"start": 0, "end": 2})], source, sid)[0].start == 3
    for quote in ("香蕉", "我我"):
        with pytest.raises(ValueError):
            validate_provenance([s.model_copy(update={"quote": quote})], source, sid)
    source[str(sid)]["text"] = "苹果和苹果"
    with pytest.raises(ValueError):
        validate_provenance([s.model_copy(update={"start": 1, "end": 3})], source, sid)
    source[str(sid)]["deleted_at"] = datetime.now(timezone.utc)
    with pytest.raises(ValueError):
        validate_provenance([s], source, sid)


def test_time():
    now = datetime(2026, 11, 16, 8, tzinfo=timezone.utc)
    a, b, p = parse_time("昨天", now)
    assert a.isoformat() == "2026-11-14T16:00:00+00:00"
    assert (b - a).days == 1 and p == "DAY"
    assert parse_time("前阵子", now) == (None, None, "UNKNOWN")
    assert parse_time("下周", now)[0].isoformat() == "2026-11-22T16:00:00+00:00"
    assert not overlaps(a, b, b, None)
    assert overlaps(a, None, b, None)
    assert parse_time("2026-11-01至2026-11-03", now)[2] == "RANGE"


def test_event_budget():
    facts = {str(i): {"event_id": i // 2, "source_position": i} for i in range(30)}
    selected, paths = expand_events([str(i) for i in range(0, 30, 2)], facts, 20)
    assert len(selected) == 20 and len(set(selected)) == 20
    assert len(paths) == 5
    for child, parent in paths.items():
        assert facts[child]["event_id"] == facts[parent]["event_id"]

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
from pydantic import ValidationError

from ame.algorithms import normalize_vector, tokenize
from ame.domain import ExtractionResult, ProviderError

PROMPTS = Path(__file__).parent / "prompts"


def validate_extraction(data, source=None):
    """Validation with diagnostics that cannot carry model text via unknown keys."""
    # Explicit null from a direct user statement means the same thing as the
    # existing omitted-speaker default. Never infer a reported speaker.
    if isinstance(data, dict) and source and source.get("role") == "user":
        facts = data.get("facts")
        if isinstance(facts, list):
            data = {
                **data,
                "facts": [
                    {**f, "speaker": {"name": "我", "kind": "PERSON"}}
                    if isinstance(f, dict)
                    and "speaker" in f
                    and f["speaker"] is None
                    and f.get("modality", "ASSERTED") in ("ASSERTED", "PLANNED")
                    else f
                    for f in facts
                ],
            }
    allowed = set(ExtractionResult.model_fields)
    from ame.domain import EntityMention, FactCandidate, Mention, Span

    for model in (EntityMention, FactCandidate, Mention, Span):
        allowed.update(model.model_fields)
    try:
        return ExtractionResult.model_validate(data), []
    except ValidationError as exc:
        errors = []
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            path = [x if isinstance(x, int) or x in allowed else "<unknown>" for x in error["loc"]]
            diagnostic = {"field_path": path, "error_type": error["type"]}
            rules = {
                "Value error, exactly one object required": "exactly_one_object_required",
                "Value error, KEEP requires facts; SKIP must have no facts": "decision_facts_inconsistent",
            }
            if error.get("msg") in rules:
                diagnostic["rule"] = rules[error["msg"]]
            errors.append(diagnostic)
        return None, errors


class Provider:
    def __init__(self, settings, call_limit=None):
        self.settings, self.call_limit = settings, call_limit
        self.calls, self.usage = 0, {}
        self.lock = threading.Lock()

    def _post(self, base, key, route, payload):
        if not base or not key:
            raise ProviderError("provider_not_configured")
        with self.lock:
            if self.call_limit is not None and self.calls >= self.call_limit:
                raise ProviderError("call_budget_exhausted")
            self.calls += 1
        try:
            r = httpx.post(
                base.rstrip("/") + "/" + route,
                headers={"Authorization": "Bearer " + key},
                json=payload,
                timeout=self.settings.request_timeout,
            )
        except httpx.RequestError:
            raise ProviderError("provider_network_error", True) from None
        if r.status_code >= 400:
            retry = None
            raw = r.headers.get("Retry-After")
            if raw:
                try:
                    retry = max(0, float(raw))
                except ValueError:
                    try:
                        retry = max(
                            0, (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds()
                        )
                    except (TypeError, ValueError):
                        pass
            raise ProviderError(
                f"provider_http_{r.status_code}", r.status_code == 429 or r.status_code >= 500, retry
            )
        try:
            data = r.json()
            with self.lock:
                for k, v in data.get("usage", {}).items():
                    if isinstance(v, (int, float)):
                        self.usage[k] = self.usage.get(k, 0) + v
            return data
        except ValueError:
            raise ProviderError("provider_invalid_json") from None

    def chat(self, prompt, payload):
        if self.settings.provider != "cloud" or not self.settings.llm_model:
            raise ProviderError("cloud_chat_not_configured")
        body = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": (PROMPTS / prompt).read_text(encoding="utf-8")},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
            ],
        }
        if self.settings.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.settings.send_temperature:
            body["temperature"] = 0
        if self.settings.llm_thinking is not None:
            body["thinking"] = {"type": self.settings.llm_thinking}
        response = self._post(self.settings.llm_base_url, self.settings.llm_api_key, "chat/completions", body)
        try:
            return json.loads(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError("provider_invalid_chat_output") from None

    def extract(self, source, context):
        if self.settings.provider == "offline":
            return self._fixture_extract(source)
        payload = {
            "current": source,
            "context": context,
            "schema": ExtractionResult.model_json_schema(),
            "prompt_version": Path(self.settings.extraction_prompt).stem,
        }
        diagnostics = []
        for attempt in range(2):
            try:
                result, errors = validate_extraction(
                    self.chat(self.settings.extraction_prompt, payload), source
                )
                if result is not None:
                    return result
            except ProviderError as e:
                if e.code != "provider_invalid_chat_output":
                    raise
                errors = [{"field_path": [], "error_type": "invalid_json_output"}]
            diagnostics.append(
                {
                    "stage": "EXTRACTION",
                    "attempt": attempt + 1,
                    "prompt_version": Path(self.settings.extraction_prompt).stem,
                    "schema_version": "extraction-v3",
                    "validation_errors": errors,
                }
            )
            payload["validation_errors"] = errors
        raise ProviderError("extraction_schema_invalid", diagnostics=diagnostics)

    def embed(self, texts):
        if self.settings.provider == "offline":
            # Explicit deterministic lexical-hashing fixture, NEVER a semantic embedding.
            vectors = []
            for text in texts:
                vector = [0.0] * self.settings.embedding_dimensions
                for token in tokenize(text) or ["empty"]:
                    digest = hashlib.sha256(token.encode()).digest()
                    vector[int.from_bytes(digest[:4], "big") % len(vector)] += 1
                vectors.append(normalize_vector(vector, len(vector)))
            return vectors
        if self.settings.provider != "cloud" or not self.settings.embed_model:
            raise ProviderError("embedding_not_configured")
        result = []
        batch_size = self.settings.embedding_batch_size
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            dashscope = self.settings.embed_protocol == "dashscope"
            if self.settings.embed_protocol not in {"openai", "dashscope"}:
                raise ProviderError("unsupported_embedding_protocol")
            data = self._post(
                self.settings.embed_base_url,
                self.settings.embed_api_key,
                "services/embeddings/text-embedding/text-embedding" if dashscope else "embeddings",
                {
                    "model": self.settings.embed_model,
                    "input": {"texts": batch},
                    "parameters": {"text_type": "document"},
                }
                if dashscope
                else {"model": self.settings.embed_model, "input": batch},
            )
            try:
                if dashscope:
                    rows = [
                        {"index": x.get("text_index", x.get("index")), "embedding": x["embedding"]}
                        for x in data["output"]["embeddings"]
                    ]
                else:
                    rows = data["data"]
                rows = sorted(rows, key=lambda x: x["index"])
                if [x["index"] for x in rows] != list(range(len(batch))):
                    raise ValueError()
                result.extend(
                    normalize_vector(x["embedding"], self.settings.embedding_dimensions) for x in rows
                )
            except (KeyError, TypeError, ValueError):
                raise ProviderError("embedding_invalid_shape") from None
        return result

    def _fixture_extract(self, source):
        """Tiny public fixture grammar for reproducible demos, not general extraction."""
        text = source["text"] or ""
        if source["role"] == "assistant":
            return ExtractionResult(decision="SKIP", reason_code="ASSISTANT_CONTEXT_ONLY")
        facts = []
        for match in re.finditer(
            r"(?:我在(?P<place>[^。；\n]+?)买了(?P<item>[^。；\n]+)|我喜欢(?P<like>[^。；\n]+)|我的回答风格是(?P<style>[^。；\n]+)|项目数据库是(?P<db>[^。；\n]+)|任务(?P<task>[^。；\n]+?)的状态是(?P<state>[^。；\n]+))",
            text,
        ):
            g = match.groupdict()
            subject = {"name": "我", "kind": "PERSON"}
            predicate, obj, kind = "purchased", g["item"], "EVENT"
            if g["like"]:
                predicate, obj, kind = "likes", g["like"], "STATE"
            elif g["style"]:
                predicate, obj, kind = "preferred_response_style", g["style"], "STATE"
            elif g["db"]:
                predicate, obj, kind = "project_database", g["db"], "STATE"
            elif g["task"]:
                subject = {"name": g["task"], "kind": "TASK"}
                predicate, obj, kind = "task_status", g["state"], "STATE"
            base = {
                "subject": subject,
                "predicate": predicate,
                "object_literal": obj,
                "fact_kind": kind,
                "event_key": str(match.start()),
                "source_spans": [
                    {
                        "source_id": str(source["id"]),
                        "start": match.start(),
                        "end": match.end(),
                        "quote": match.group(),
                    }
                ],
            }
            facts.append(base)
            if g["place"]:
                facts.append({**base, "predicate": "visited", "object_literal": g["place"]})
        return ExtractionResult.model_validate(
            {
                "decision": "KEEP" if facts else "SKIP",
                "reason_code": "OFFLINE_FIXTURE_MATCH" if facts else "OFFLINE_FIXTURE_NO_MATCH",
                "facts": facts,
            }
        )

    def answer(self, query, evidence):
        if self.settings.provider == "offline":
            return {"text": "离线夹具模式仅返回证据，不生成语义回答。", "claims": [], "mode": "offline"}
        evidence = [
            {
                k: v
                for k, v in item.items()
                if k in {"fact", "provenance_status", "source_spans", "valid_time", "conflict_status"}
            }
            for item in evidence
        ]
        from pydantic import ValidationError

        from ame.answers import AnswerSelection, Verification, select_claim

        schema = AnswerSelection.model_json_schema()
        properties = schema["properties"]
        # Ground the output vocabulary in this visible evidence package. Names
        # are deliberately not converted to IDs: duplicate names are possible.
        properties["target_subject"]["enum"] = [
            None,
            *sorted(
                {
                    str(e["fact"]["subject_entity_id"])
                    for e in evidence
                    if e.get("fact", {}).get("subject_entity_id")
                }
            ),
        ]
        properties["target_predicate"]["enum"] = [
            None,
            *sorted({e["fact"]["predicate"] for e in evidence if e.get("fact", {}).get("predicate")}),
        ]
        fact_ids = sorted({str(e["fact"]["id"]) for e in evidence if e.get("fact", {}).get("id")})
        properties["terminal_fact_id"]["enum"] = [None, *fact_ids]
        for name in ("supporting_fact_ids", "relation_chain"):
            properties[name]["items"]["enum"] = fact_ids
        selection_payload = {"query": query, "evidence": evidence, "selection_schema": schema}
        for attempt in range(2):
            generated = self.chat(self.settings.answer_prompt, selection_payload)
            try:
                selection = AnswerSelection.model_validate(generated)
                claim = select_claim(selection, evidence, query)
                break
            except (ValidationError, ValueError, KeyError, TypeError) as error:
                reason = str(error) if type(error) is ValueError else "invalid_answer_selection"
                if attempt == 0 and reason in {"target_slot_mismatch", "invalid_answer_selection"}:
                    selection_payload["validation_errors"] = {
                        "code": reason,
                        "rule": "Copy target_subject from terminal fact subject_entity_id, never its name; copy target_predicate from that same fact. All IDs must be in selection_schema enums.",
                    }
                    continue
                return {
                    "text": "现有记忆不足以判断。",
                    "claims": [],
                    "mode": "cloud",
                    "rejection_reason": reason,
                }
        allowed = {str(e["fact"]["id"]): e for e in evidence}
        claims = [claim]
        payload = [
            {"index": i, "claim": c, "evidence": [allowed[str(x)] for x in c["evidence_ids"]]}
            for i, c in enumerate(claims)
        ]
        verification = self.chat(self.settings.verification_prompt, {"query": query, "items": payload})
        try:
            verification = Verification.model_validate(verification).model_dump()
        except ValidationError:
            return {
                "text": "现有记忆不足以判断。",
                "claims": [],
                "mode": "cloud",
                "rejection_reason": "invalid_verification",
            }
        if verification["answers_query"] is not True:
            return {
                "text": "现有记忆不足以判断。",
                "claims": [],
                "mode": "cloud",
                "rejection_reason": verification.get("reason_code") or "verification_query_mismatch",
            }
        if verification.get("reason_code") not in (None, "SUPPORTED"):
            return {
                "text": "现有记忆不足以判断。",
                "claims": [],
                "mode": "cloud",
                "rejection_reason": "verification_reason_inconsistent",
            }
        verdicts = verification.get("verdicts", [])
        if sorted(v["index"] for v in verdicts) != list(range(len(claims))):
            return {
                "text": "现有记忆不足以判断。",
                "claims": [],
                "mode": "cloud",
                "rejection_reason": "verification_index_mismatch",
            }
        accepted = []
        for i, c in enumerate(claims):
            votes = [v.get("status") for v in verdicts if v.get("index") == i]
            disputed = any(allowed[str(x)]["conflict_status"] != "CLEAR" for x in c["evidence_ids"])
            if votes == ["SUPPORTED"] and not disputed:
                accepted.append(c)
        conflict = any(e["conflict_status"] != "CLEAR" for e in evidence)
        return {
            "text": "\n".join(c["text"] for c in accepted)
            or ("记忆存在冲突，现有证据不足以判断。" if conflict else "现有记忆不足以判断。"),
            "claims": accepted,
            "mode": "cloud",
        }

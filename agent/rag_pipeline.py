"""Final customer-facing generation: one LLM call, no raw response logs."""

import time

from pydantic import ValidationError

from agent.llm_client import LLMError
from agent.schemas import RAGResponse
from agent.prompt_builder import build_messages
from agent.citation_validator import (
    validate_citations, resolve_citations, CitationValidationError
)


class RAGPipeline:
    def __init__(self, retriever, llm_client, top_k: int = 3):
        self.retriever = retriever
        self.llm_client = llm_client
        self.top_k = top_k
        self.last_trace = {
            "latency_ms": None,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    @staticmethod
    def format_answer(claims: list[dict]) -> str:
        return "\n".join(
            claim["text"] + " " + " ".join(
                f"[{citation['evidence_id']}]" for citation in claim["citations"]
            )
            for claim in claims
        )

    def run(self, query: str, tool_results: list[dict] | None = None,
            retrieval_response: dict | None = None,
            decision_context: dict | None = None) -> dict:
        self.last_trace = {
            "latency_ms": None,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        trace = {"errors": []}
        result = {
            "query": query, "status": "error", "answer": "", "claims": [],
            "refusal_reason": "", "trace": trace
        }
        try:
            if retrieval_response is None:
                retrieval_response = self.retriever.retrieve_with_trace(
                    query=query, top_k=self.top_k, mode="hybrid"
                )
            messages, evidence_map = build_messages(
                query, retrieval_response["results"], tool_results, decision_context
            )
            schema = RAGResponse.model_json_schema()
            schema["$defs"]["GroundedClaim"]["properties"]["citations"]["items"] = {
                "type": "string", "enum": list(evidence_map)
            }
            call_started = time.perf_counter()
            try:
                response = self.llm_client.chat(
                    messages=messages, response_format=schema
                )
            finally:
                self.last_trace["latency_ms"] = (
                    time.perf_counter() - call_started
                ) * 1000
            usage = response.get("usage") or {}
            self.last_trace["input_tokens"] = usage.get("prompt_tokens", 0)
            self.last_trace["output_tokens"] = usage.get("completion_tokens", 0)
            validated = RAGResponse.model_validate_json(response["content"])
            validate_citations(validated, evidence_map)
            claims = resolve_citations(validated, evidence_map)
            result.update(
                status=validated.status,
                claims=claims,
                refusal_reason=validated.refusal_reason,
                answer=self.format_answer(claims) if claims else (
                    validated.refusal_reason or "I could not verify an answer."
                )
            )
        except (LLMError, ValidationError, CitationValidationError, ValueError, KeyError) as exc:
            trace["errors"].append({"type": type(exc).__name__})
            result["answer"] = "I could not produce a verified response. Please try again."
        return result

"""One LLM call combines intent, eligibility, and service-request routing."""

import json
import time
from datetime import date

from agent.prompts import TOOL_PLANNER_SYSTEM_PROMPT
from agent.schemas import PlanningDecision
from tools.service_tools import parse_routing_policy


class ToolPlanner:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.last_trace = {
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    def plan(self, query: str, account_state: dict,
             policy_evidence: list[dict], routing_policy_id: str) -> PlanningDecision:
        self.last_trace = {
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        evidence = [
            {
                "evidence_id": f"E{index}",
                "document_id": chunk.get("metadata", {}).get("document_id"),
                "title": chunk["title"],
                "text": chunk["text"],
            }
            for index, chunk in enumerate(policy_evidence, 1)
        ]
        ids = {row["evidence_id"] for row in evidence}
        routing_ids = {
            row["evidence_id"] for row in evidence
            if row["document_id"] == routing_policy_id
        }

        # Allowed categories come from the same parser the tool uses,
        # so planner and tool can never disagree.
        routing_chunks = [
            chunk for chunk in policy_evidence
            if chunk.get("metadata", {}).get("document_id") == routing_policy_id
        ]
        queues, fallback = parse_routing_policy(routing_chunks)
        allowed = sorted(queues)

        schema = PlanningDecision.model_json_schema()
        # No further retrieval action is possible in this two-call flow.
        schema["properties"]["action"]["enum"] = ["final_answer", "raise_service_request"]
        schema["properties"]["evidence_ids"]["items"] = {
            "type": "string", "enum": sorted(ids)
        }
        # Patch the enum into the existing category schema instead of
        # replacing it, so pydantic's title/default/constraints survive.
        category_schema = schema["properties"]["category"]
        if "anyOf" in category_schema:
            for option in category_schema["anyOf"]:
                if option.get("type") == "string":
                    option["enum"] = allowed
        else:
            category_schema["enum"] = allowed

        messages = [
            {"role": "system", "content": TOOL_PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({
                "question": query,
                "as_of_date": date.today().isoformat(),
                "account_state": account_state,
                "routing_policy_id": routing_policy_id,
                "allowed_categories": [
                    {"category": q, "sla_hours": queues[q]} for q in allowed
                ],
                "fallback_category": fallback,
                "policy_evidence": evidence,
            }, ensure_ascii=False)},
        ]

        for attempt in range(2):
            call_started = time.perf_counter()
            try:
                response = self.llm_client.chat(
                    messages=messages, response_format=schema
                )
            finally:
                self.last_trace["latency_ms"] += (
                    time.perf_counter() - call_started
                ) * 1000
            usage = response.get("usage") or {}
            self.last_trace["input_tokens"] += usage.get("prompt_tokens", 0)
            self.last_trace["output_tokens"] += usage.get("completion_tokens", 0)
            try:
                raw = json.loads(response["content"])
                # Deterministic cleanup: the contract requires nulls here.
                if raw.get("action") == "final_answer":
                    raw["category"] = None
                    raw["summary"] = None
                plan = PlanningDecision.model_validate_json(json.dumps(raw))

                if not set(plan.evidence_ids).issubset(ids):
                    raise ValueError("Planner cited unknown policy evidence.")
                if plan.action == "raise_service_request":
                    if not (set(plan.evidence_ids) & routing_ids):
                        raise ValueError("Service request missing routing policy evidence.")
                    # Defence in depth in case the provider ignores the enum.
                    if plan.category not in queues:
                        raise ValueError(
                            f"Planner chose unknown category: {plan.category}"
                        )
                return plan
            except ValueError as exc:  # also covers ValidationError, JSONDecodeError
                if attempt == 1:
                    raise
                if isinstance(exc, ValidationError):
                    problems = "; ".join(
                        e["msg"] for e in exc.errors(include_input=False)
                    )
                else:
                    problems = str(exc)
                messages = messages + [
                    {"role": "assistant", "content": response["content"]},
                    {"role": "user", "content": (
                        f"Your previous decision was rejected: {problems}. "
                        "Return a corrected decision that follows the hard "
                        "constraints, cites only supplied evidence IDs, and "
                        "uses an allowed category."
                    )},
                ]
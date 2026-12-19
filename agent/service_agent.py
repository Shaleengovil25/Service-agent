"""Two-call agent: hybrid retrieval -> planning -> optional tool -> answer."""

import re
import time

from pydantic import ValidationError

from agent.llm_client import LLMError
from agent.rag_pipeline import RAGPipeline
from agent.tool_planner import ToolPlanner
from agent.tool_executor import ToolExecutor
from agent.prompt_builder import RESTRICTED_ACCOUNT_FIELDS

ROUTING_POLICY_ID = "POL-SVC-006"


class ServiceAgent:
    def __init__(self, retriever, llm_client, top_k: int = 3,
                 trace_enabled: bool = False):
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        self.retriever = retriever
        self.top_k = top_k
        self.trace_enabled = trace_enabled
        self.customer_id = None
        self.account_state = None
        self.planner = ToolPlanner(llm_client)
        self.executor = ToolExecutor()
        self.rag_pipeline = RAGPipeline(retriever, llm_client, top_k)
        self.routing_chunks = [
            chunk for chunk in retriever.vector_store.chunks
            if chunk.get("metadata", {}).get("document_id") == ROUTING_POLICY_ID
        ]
        if not self.routing_chunks:
            raise RuntimeError("Routing policy not found in index.")

    @property
    def session_active(self) -> bool:
        return self.customer_id is not None and self.account_state is not None

    def start_session(self, customer_id: str) -> dict:
        self.end_session()
        result = self.executor.fetch_account(customer_id)
        if result["status"] == "success":
            self.customer_id = customer_id
            self.account_state = result["data"]
        return {"status": result["status"], "trace": result["trace"]}

    def end_session(self):
        self.customer_id = None
        self.account_state = None

    def attach_routing_evidence(self, retrieval_response: dict) -> dict:
        results = list(retrieval_response["results"])
        existing = {chunk["chunk_id"] for chunk in results}
        for chunk in self.routing_chunks:
            if chunk["chunk_id"] not in existing:
                results.append({**chunk, "rank": len(results) + 1, "score": 0.0})
                existing.add(chunk["chunk_id"])
        return {**retrieval_response, "results": results}

    @staticmethod
    def safe_response(query: str, status: str, answer: str) -> dict:
        return {"query": query, "status": status, "answer": answer, "claims": [],
                "refusal_reason": "", "service_requests": []}

    def _finish_request(self, result: dict, trace: dict,
                        started_at: float) -> dict:
        if getattr(self, "trace_enabled", False):
            trace["total_latency_ms"] = (
                time.perf_counter() - started_at
            ) * 1000
            result.setdefault("trace", {})["request"] = trace
        return result

    def _contains_restricted_value(self, text: str) -> bool:
        # Narrow MVP check: do not repeat the customer's exact internal score
        # or raw internal field labels. This is not exhaustive DLP.
        score = self.account_state.get("behavioural_score")
        if score is not None and re.search(
            rf"(?<!\d){re.escape(str(score))}(?!\d)", text
        ):
            return True
        return any(field in text.lower() for field in RESTRICTED_ACCOUNT_FIELDS)

    def run(self, query: str) -> dict:
        started_at = time.perf_counter()
        request_trace = {
            "retrieval_latency_ms": None,
            "llm_call_1": {
                "latency_ms": None,
                "input_tokens": 0,
                "output_tokens": 0,
            },
            "llm_call_2": {
                "latency_ms": None,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        }
        if not self.session_active:
            return self._finish_request(
                self.safe_response(
                    query, "session_required", "Please provide a valid customer ID."
                ),
                request_trace,
                started_at,
            )
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        created_request = None
        try:
            # Retrieval before any LLM call; no separate query rewriting.
            retrieved = self.retriever.retrieve_with_trace(
                query=query, top_k=self.top_k, mode="hybrid"
            )
            request_trace["retrieval_latency_ms"] = retrieved["trace"][
                "timings"
            ]["total_ms"]
            print(f"\n[Retrieval] Top-{self.top_k} policy chunks:", flush=True)
            for index, chunk in enumerate(retrieved["results"], start=1):
                print(
                    f"  [E{index}] {chunk['title']} | {chunk['section']}",
                    flush=True
                )

            retrieval_response = self.attach_routing_evidence(retrieved)
            original = {chunk["chunk_id"] for chunk in retrieved["results"]}
            extra = [chunk for chunk in retrieval_response["results"]
                     if chunk["chunk_id"] not in original]
            if extra:
                print("[Additional routing policy]", flush=True)
                for index, chunk in enumerate(
                    extra, start=len(retrieved["results"]) + 1
                ):
                    print(
                        f"  [E{index}] {chunk['title']} | {chunk['section']}",
                        flush=True
                    )

            # LLM 1: planning + assessment + queue selection.
            print("[LLM 1/2] Planning and policy assessment...", flush=True)
            try:
                plan = self.planner.plan(
                    query=query, account_state=self.account_state,
                    policy_evidence=retrieval_response["results"],
                    routing_policy_id=ROUTING_POLICY_ID,
                )
            finally:
                planner_trace = getattr(self.planner, "last_trace", None)
                if isinstance(planner_trace, dict):
                    request_trace["llm_call_1"].update(planner_trace)
            print(f"[Plan] {plan.action} | outcome: {plan.outcome}", flush=True)

            tool_results = [{"tool": "get_account_state", "data": self.account_state}]
            request_status = "not_created"
            if plan.action == "raise_service_request":
                if self._contains_restricted_value(plan.summary or ""):
                    raise ValueError("Service request summary contains restricted data.")
                print("[Tool] Creating service request...", flush=True)
                print(f"plan: {plan}", flush=True)
                execution = self.executor.execute_service_request(
                    customer_id=self.customer_id, plan=plan
                )
                print(f"[Tool] Service request execution status: {execution['status']}", flush=True)
                if execution["status"] == "success":
                    created_request = execution["data"]
                    tool_results.append({"tool": "raise_service_request", "data": created_request})
                    request_status = "created"
                    print("[Tool] Service request created.", flush=True)
                else:
                    request_status = "failed"
                    print("[Tool] Service request not created.", flush=True)
            else:
                print("[Tool] No service request created.", flush=True)

            # Pass the disposition, not full internal planner/assessment data.
            reason = plan.customer_facing_reason
            if request_status == "failed" or self._contains_restricted_value(reason):
                reason = ""
            decision_context = {
                "action": plan.action, "outcome": plan.outcome,
                "request_status": request_status,
                "policy_evidence_ids": plan.evidence_ids,
                "customer_facing_reason": reason,
            }

            # LLM 2: generation using filtered account data and actual results.
            print("[LLM 2/2] Generating grounded answer...", flush=True)
            try:
                result = self.rag_pipeline.run(
                    query=query, tool_results=tool_results,
                    retrieval_response=retrieval_response,
                    decision_context=decision_context,
                )
            finally:
                generation_trace = getattr(
                    self.rag_pipeline, "last_trace", None
                )
                if isinstance(generation_trace, dict):
                    request_trace["llm_call_2"].update(generation_trace)
            print(f"[Answer] status: {result['status']}", flush=True)

            if self._contains_restricted_value(
                result.get("answer", "") + " " + result.get("refusal_reason", "")
            ):
                result = self.safe_response(
                    query, "error", "I could not provide a verified response."
                )

            if request_status == "failed":
                result = self.safe_response(
                    query, "error",
                    "I could not submit your service request just now, so no "
                    "request has been created. Please try again shortly or "
                    "contact the bank directly.",
                )

            # Deterministically acknowledge a successful request even if
            # generation did not mention it, without making another LLM call.
            if created_request is not None and (
                created_request["request_id"] not in result["answer"]
            ):
                confirmation = (
                    f"Your service request has been created with reference "
                    f"{created_request['request_id']} and routed to "
                    f"{created_request['queue']}. [T2]"
                )
                result["answer"] = confirmation + "\n" + result["answer"]
                result.setdefault("claims", []).insert(0, {
                    "text": confirmation.removesuffix(" [T2]"),
                    "citations": [{
                        "evidence_id": "T2", "evidence_type": "tool",
                        "tool": "raise_service_request", "source": "raise_service_request",
                        "title": "raise_service_request", "section": "Tool result",
                        "document_id": None, "chunk_id": None,
                    }]
                })
            result["service_requests"] = [created_request] if created_request else []
            return self._finish_request(result, request_trace, started_at)

        except (LLMError, ValidationError, ValueError, KeyError) as exc:
            print(f"[Error] {type(exc).__name__}", flush=True)
            if created_request is not None:
                response = self.safe_response(
                    query, "error", f"Your service request was created with reference "
                    f"{created_request['request_id']}. I could not verify the remaining answer."
                )
                response["service_requests"] = [created_request]
                return self._finish_request(
                    response, request_trace, started_at
                )
            return self._finish_request(
                self.safe_response(
                    query, "error", "I could not process your request reliably."
                ),
                request_trace,
                started_at,
            )

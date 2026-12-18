"""Structured output contracts shared by the planner and RAG pipeline.

Requires Pydantic v2. No bank policy, eligibility threshold, or queue
allowlist is hardcoded here; queue validation belongs to the tool.
"""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
EvidenceID = Annotated[str, StringConstraints(pattern=r"^[ET][1-9][0-9]*$")]


class SchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class GroundedClaim(SchemaModel):
    text: NonEmptyText
    citations: list[EvidenceID] = Field(min_length=1)


class RAGResponse(SchemaModel):
    status: Literal["answered", "insufficient_evidence", "refused"]
    claims: list[GroundedClaim]
    refusal_reason: str

    @model_validator(mode="after")
    def validate_response(self):
        if self.status == "answered" and not self.claims:
            raise ValueError("An answered response must contain at least one grounded claim.")

        if self.status != "answered" and not self.claims and not self.refusal_reason.strip():
            raise ValueError("A response without claims must explain why it cannot answer.")

        # Partial answers and negative eligibility decisions may still contain
        # grounded claims and a nonempty refusal_reason.
        return self


class AgentPlan(SchemaModel):
    action: Literal["retrieve_policy", "raise_service_request", "final_answer"]
    category: NonEmptyText | None = None
    summary: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_action_arguments(self):
        if self.action == "raise_service_request":
            if self.category is None or self.summary is None:
                raise ValueError("Service request requires category and summary.")
        elif self.category is not None or self.summary is not None:
            raise ValueError("Only service request actions can include category or summary.")
        return self


class PolicyRoute(SchemaModel):
    needs_policy: bool
    search_query: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_search_query(self):
        if self.needs_policy and not self.search_query:
            raise ValueError("Policy retrieval requires a search query.")
        if not self.needs_policy and self.search_query is not None:
            raise ValueError("search_query must be null when policy retrieval is unnecessary.")
        return self


class ServiceRequestAssessment(SchemaModel):
    outcome: Literal["allowed", "denied", "not_applicable", "uncertain"]
    reason: NonEmptyText
    # The planner verifies membership in the actual evidence map and
    # downgrades unsupported allowed/denied assessments to uncertain.
    evidence_ids: list[EvidenceID]


class PlanningDecision(AgentPlan):
    """Single planning and eligibility response, after policy retrieval."""

    outcome: Literal["allowed", "denied", "not_applicable", "uncertain"]
    evidence_ids: list[EvidenceID]
    customer_facing_reason: str

    @model_validator(mode="after")
    def validate_planning_decision(self):
        if self.action == "retrieve_policy":
            raise ValueError("Policy retrieval has already happened.")
        if self.action == "raise_service_request" and self.outcome not in (
            "allowed", "not_applicable"
        ):
            raise ValueError("A denied or uncertain action cannot create a request.")
        if self.action == "raise_service_request" and not self.evidence_ids:
            raise ValueError("Service request requires supporting policy evidence.")
        if self.outcome in ("allowed", "denied") and not self.evidence_ids:
            raise ValueError("Policy eligibility decision requires evidence.")
        if self.outcome in ("denied", "uncertain") and not self.customer_facing_reason.strip():
            raise ValueError("Provide a customer-facing explanation.")
        return self

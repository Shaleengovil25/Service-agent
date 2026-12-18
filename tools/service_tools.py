import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tools.exceptions import InvalidCategory, RoutingPolicyError


BASE_DIR = Path(__file__).resolve().parent.parent
ROUTING_POLICY_ID = "POL-SVC-006"

# Parse the published routing document's syntax, not intent keywords or
# a hardcoded list of queues. Whitespace accommodates line wrapping.
_QUEUE = r"[A-Z][A-Z0-9_]*"
_DURATION = r"(\d+)\s*(hours?|working\s+days?)"
_EXPLICIT = re.compile(r"->\s*(" + _QUEUE + r")\s*,\s*SLA\s+" + _DURATION)
_FALLBACK = re.compile(
    r"routed\s+to\s+(" + _QUEUE + r")\s+and\s+must\s+be\s+reviewed"
    r"\s+by\s+a\s+human\s+within\s+" + _DURATION
)


def parse_routing_policy(chunks: list[dict]) -> tuple[dict[str, int], str]:
    """Extract the queue allowlist, SLA hours and fallback from indexed text."""
    texts = [
        chunk["text"] for chunk in chunks
        if chunk.get("metadata", {}).get("document_id") == ROUTING_POLICY_ID
    ]
    if not texts:
        raise RoutingPolicyError(f"Missing {ROUTING_POLICY_ID}.")

    text = "\n".join(texts)
    rows = _EXPLICIT.findall(text)
    fallback_rows = _FALLBACK.findall(text)

    # Reject partial extraction of route lines instead of silently omitting
    # categories. Duplicate chunks are harmless if the SLA agrees.
    route_mentions = re.findall(r"->\s*" + _QUEUE + r"\b", text)
    if not rows or len(rows) != len(route_mentions) or not fallback_rows:
        raise RoutingPolicyError("Unrecognized routing policy format.")

    queues = {}
    for queue, amount, unit in rows + fallback_rows:
        hours = int(amount) * (1 if unit.startswith("hour") else 24)
        if hours <= 0 or (queue in queues and queues[queue] != hours):
            raise RoutingPolicyError("Conflicting or invalid routing SLA.")
        queues[queue] = hours

    fallback_names = {row[0] for row in fallback_rows}
    if len(fallback_names) != 1:
        raise RoutingPolicyError("Ambiguous fallback queue.")
    return queues, fallback_names.pop()


class ServiceRequestTool:
    """Local simulated service-request store, configured from policy evidence."""

    def __init__(self, policy_chunks: list[dict], request_path: Path | None = None):
        self.queues, self.fallback = parse_routing_policy(policy_chunks)
        self.request_path = (
            Path(request_path) if request_path is not None
            else BASE_DIR / "data" / "service_requests.jsonl"
        )

    def raise_service_request(
        self, customer_id: str, category: str, summary: str
    ) -> dict:
        if category not in self.queues:
            raise InvalidCategory(f"Unrecognized category: {category}")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Request summary cannot be empty.")

        result = {
            "request_id": f"SR-{uuid4().hex.upper()}",
            "queue": category,
            "sla_hours": self.queues[category],
        }
        record = {
            **result,
            "customer_id": customer_id,
            "summary": summary.strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        self.request_path.parent.mkdir(parents=True, exist_ok=True)
        with self.request_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        return result


# The public tool retains the supplied three-argument function contract.
# Configure once at application startup from the same indexed policy snapshot.
_service_tool: ServiceRequestTool | None = None


def configure_service_requests(
    policy_chunks: list[dict], request_path: Path | None = None
) -> ServiceRequestTool:
    global _service_tool
    _service_tool = ServiceRequestTool(policy_chunks, request_path)
    return _service_tool


def raise_service_request(customer_id: str, category: str, summary: str) -> dict:
    if _service_tool is None:
        raise RoutingPolicyError("Service request tool is not configured.")
    return _service_tool.raise_service_request(customer_id, category, summary)

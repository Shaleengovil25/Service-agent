import json

from agent.prompts import CUSTOMER_RESPONSE_SYSTEM_PROMPT

# Only account attributes authorised for final response generation.
# Internal planning still receives the full verified account record.
RESTRICTED_ACCOUNT_FIELDS = {
    "customer_id", "vulnerable_flag", "kyc_risk_band", "behavioural_score"
}


def public_tool_data(tool: str, data: dict) -> dict:
    if tool == "get_account_state":
        return {key: value for key, value in data.items()
                if key not in RESTRICTED_ACCOUNT_FIELDS}
    return data


def build_messages(query: str, chunks: list[dict],
                   tool_results: list[dict] | None = None,
                   decision_context: dict | None = None) -> tuple[list[dict], dict]:
    evidence_map = {}
    policies = []
    tools = []
    for index, chunk in enumerate(chunks, 1):
        eid = f"E{index}"
        evidence_map[eid] = {**chunk, "evidence_type": "policy"}
        policies.append({
            "evidence_id": eid,
            "document_id": chunk.get("metadata", {}).get("document_id"),
            "title": chunk["title"],
            "section": chunk["section"],
            "source": chunk["source"],
            "text": chunk["text"],
        })
    for index, result in enumerate(tool_results or [], 1):
        eid = f"T{index}"
        item = {
            "evidence_type": "tool",
            "tool": result["tool"],
            "data": public_tool_data(result["tool"], result["data"])
        }
        evidence_map[eid] = item
        tools.append({"evidence_id": eid, **item})
    payload = {
        "question": query,
        "policy_evidence": policies,
        "tool_evidence": tools,
        "decision_context": decision_context or {},
    }
    return [
        {"role": "system", "content": CUSTOMER_RESPONSE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], evidence_map

from agent.schemas import RAGResponse


class CitationValidationError(ValueError):
    """Raised when a response contains invalid citations."""


def validate_citations(
    response: RAGResponse,
    evidence_map: dict
) -> None:

    for claim in response.claims:

        if not claim.citations:

            raise CitationValidationError(
                "Claim contains no citations."
            )

        for citation in claim.citations:

            if citation not in evidence_map:

                raise CitationValidationError(
                    f"Unknown evidence ID: {citation}"
                )


def resolve_citations(
    response: RAGResponse,
    evidence_map: dict
) -> list[dict]:

    resolved_claims = []

    for claim in response.claims:

        citations = []

        unique_ids = list(
            dict.fromkeys(claim.citations)
        )

        for evidence_id in unique_ids:

            evidence = evidence_map[evidence_id]

            evidence_type = evidence.get(
                "evidence_type",
                "policy"
            )

            if evidence_type == "tool":

                citations.append({
                    "evidence_id": evidence_id,
                    "evidence_type": "tool",
                    "tool": evidence["tool"],
                    "chunk_id": None,
                    "document_id": None,
                    "source": evidence["tool"],
                    "section": "Tool result",
                    "title": evidence["tool"]
                })

            else:

                metadata = evidence.get(
                    "metadata",
                    {}
                )

                citations.append({
                    "evidence_id": evidence_id,
                    "evidence_type": "policy",
                    "chunk_id": evidence["chunk_id"],
                    "document_id": metadata.get(
                        "document_id"
                    ),
                    "source": evidence["source"],
                    "section": evidence["section"],
                    "title": evidence["title"]
                })

        resolved_claims.append({
            "text": claim.text,
            "citations": citations
        })

    return resolved_claims